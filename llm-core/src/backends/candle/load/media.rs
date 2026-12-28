//! Vision / audio encoders: locate the projector, probe each encoder once,
//! and record what media the loaded model accepts.

use super::super::*;

/// Loads the vision encoder at `path`, runs it once and drops it: how many
/// embeddings an image becomes, or why the encoder cannot run.
fn probe_vision(path: &Path, dev: &Device, compute_dtype: DType) -> Result<ImageSizing> {
    let probe_on = |d: &Device| -> Result<ImageSizing> {
        let enc = VisionEncoder::load(path, d)?;
        let dt = if d.is_cpu() { DType::F32 } else { compute_dtype };
        let run = |w: usize, h: usize| -> Result<usize> {
            let n = enc.encode(&Tensor::zeros((1, 3, h, w), dt, d)?)?.dim(1)?;
            d.synchronize()?;
            Ok(n)
        };
        let Some(native) = enc.native else {
            return Ok(ImageSizing::Fixed { side: enc.image_size, tokens: run(enc.image_size, enc.image_size)? });
        };
        // A shape with unlike sides shows whether rows and columns are told
        // apart.
        let (w, h) = native.target(640, 400);
        let (got, want) = (run(w, h)?, native.tokens(640, 400));
        if got != want {
            return Err(anyhow!("a {w}x{h} image became {got} embeddings instead of {want}"));
        }
        Ok(native)
    };
    // On the device (fast). The host only measures: requests always run on
    // the compute device. It is tried only when the device lacked memory; any
    // other failure (unsupported weights, ...) would happen there too.
    probe_on(dev).or_else(|e| {
        if format!("{e:?}").contains("OUT_OF_MEMORY") {
            tracing::info!("vision probe ran out of device memory; measuring on the host");
            probe_on(&Device::Cpu)
        } else {
            Err(e)
        }
    })
}

impl CandleBackend {
    /// Starts the vision check beside the weight load when the device holds
    /// both; [`Self::attach_media_encoders`] collects it, or runs it itself.
    pub(super) fn start_vision_probe(&mut self, path: &Path, map: &crate::loader::st_map::SafetensorsMap) {
        // The encoder is as large as the part of the files the text model
        // leaves out, or smaller.
        let (_, all) = map.sizes();
        if self.device.is_cpu() || self.custom_mmproj_path.is_some() || all > self.gpu_cache_budget {
            return;
        }
        let (path, dev, dtype) = (path.to_path_buf(), self.device.clone(), self.compute_dtype);
        self.vision_probe = std::thread::Builder::new()
            .name("vision-probe".into())
            .spawn(move || probe_vision(&path, &dev, dtype))
            .ok();
    }

    /// Attaches (lazily loaded) media encoders and updates `meta`'s media fields.
    pub(super) fn attach_media_encoders(&mut self, path: &Path, meta: &mut ModelMeta) -> Result<()> {
        let dev = self.device.clone();
        let is_gguf = self.weights_from_gguf;
        let custom_mmproj = self.custom_mmproj_path.clone();

        // Media encoders: probe each once on the HOST to measure how many
        // embeddings one image / audio clip becomes (callers size prompt
        // placeholder runs from these numbers, so they never drift from what
        // the encoder emits), then drop it. The device copy loads lazily on
        // the first request carrying that media type, so text-only serving
        // spends no device memory on media towers. LLM_EAGER_MEDIA=1 loads
        // them onto the device now instead.
        //
        // An encoder that cannot run its probe is DISABLED, not fatal: the
        // text model still serves and a request attaching that media type
        // is refused with the reason.
        let eager_media = matches!(std::env::var("LLM_EAGER_MEDIA").as_deref(), Ok("1") | Ok("true"));
        let media_path = || {
            custom_mmproj.clone().unwrap_or_else(|| {
                if is_gguf {
                    find_mmproj_path(path).unwrap_or_else(|| path.to_path_buf())
                } else {
                    path.to_path_buf()
                }
            })
        };
        self.vision_src = None;
        self.audio_src = None;
        *self.vision_encoder.lock() = None;
        *self.audio_encoder.lock() = None;
        // Media can only reach the model through the graph's splice ops. A
        // graph without them (e.g. a text-only ATen export, which does not
        // contain the HF media merge) cannot consume images/audio: skip the
        // encoders and let requests carrying media fail explicitly instead
        // of silently ignoring the attachment.
        let (graph_takes_images, graph_takes_audio) = self.graph.as_ref().map_or((false, false), |g| {
            (
                g.ops.iter().any(|o| matches!(o, Operator::SpliceTensors { .. })),
                g.ops.iter().any(|o| matches!(o, Operator::SpliceAudioTensors { .. })),
            )
        });
        for (has, takes, kind) in [
            (&mut meta.has_vision_encoder, graph_takes_images, "image"),
            (&mut meta.has_audio_encoder, graph_takes_audio, "audio"),
        ] {
            if *has && !takes {
                println!("  [mmproj] {kind} input not available: this graph has no media splice (text-only export); requests with {kind}s are rejected");
                *has = false;
            }
        }
        if meta.has_vision_encoder {
            let vision_path = media_path();
            let started = self.vision_probe.take();
            let probe = match started.map(|h| h.join()) {
                Some(Ok(r)) => r,
                // Not started early, or it died: measure now.
                _ => probe_vision(&vision_path, &dev, self.compute_dtype),
            };
            match probe {
                Ok(sizing) => {
                    let size = match sizing {
                        ImageSizing::Fixed { side, tokens } => format!("{tokens} embeddings ({side}x{side})"),
                        ImageSizing::Native { min_tokens, max_tokens, .. } => format!("{min_tokens} to {max_tokens} embeddings by size"),
                    };
                    println!("  [mmproj] vision encoder: one image = {size} (loads onto the device on first image)");
                    meta.image_sizing = Some(sizing);
                    self.vision_src = Some(vision_path.clone());
                    if eager_media {
                        *self.vision_encoder.lock() = Some(std::sync::Arc::new(VisionEncoder::load(&vision_path, &dev)?));
                    }
                }
                Err(e) => {
                    tracing::warn!("vision encoder failed its load-time probe; image input DISABLED: {e:#}");
                    println!("  [mmproj] vision encoder DISABLED (probe failed: {e:#})");
                    // Clients see the cause without the paths around it.
                    meta.image_off = Some(e.root_cause().to_string());
                }
            }
        }
        if meta.has_audio_encoder {
            let audio_path = media_path();
            let probe_on = |d: &Device| -> Result<(usize, bool)> {
                let enc = AudioEncoder::load(&audio_path, d)?;
                let dt = if d.is_cpu() { DType::F32 } else { self.compute_dtype };
                let wav = crate::types::MediaSource::Bytes(silent_wav_16k(16_000).into());
                let (mel, valid) = crate::backends::audio::load_audio(&wav, d, enc.architecture)?;
                let n = enc.encode(&mel.to_dtype(dt)?, valid)?.dim(1)?;
                d.synchronize()?;
                Ok((n, enc.output_follows_length()))
            };
            // Retry on the host only when the device lacked memory; any other
            // failure (unsupported weights, ...) would fail there too.
            let probe = probe_on(&dev).or_else(|e| {
                if format!("{e:?}").contains("OUT_OF_MEMORY") {
                    tracing::info!("audio probe ran out of device memory; measuring on the host");
                    probe_on(&Device::Cpu)
                } else {
                    Err(e)
                }
            });
            match probe {
                Ok((n, follows_length)) => {
                    let per = if follows_length { "one second" } else { "one clip" };
                    println!("  [mmproj] audio encoder: {per} = {n} embeddings (loads onto the device on first clip)");
                    meta.audio_token_count = Some(n);
                    meta.audio_tokens_follow_length = follows_length;
                    self.audio_src = Some(audio_path.clone());
                    if eager_media {
                        *self.audio_encoder.lock() = Some(std::sync::Arc::new(AudioEncoder::load(&audio_path, &dev)?));
                    }
                }
                Err(e) => {
                    tracing::warn!("audio encoder failed its load-time probe; audio input DISABLED: {e:#}");
                    println!("  [mmproj] audio encoder DISABLED (probe failed: {e:#})");
                    // Clients see the cause without the paths around it.
                    meta.audio_off = Some(e.root_cause().to_string());
                }
            }
        }
        Ok(())
    }

    /// Thin wrapper: resolve a weight tensor by delegating to `WeightStore`.
    ///
    /// This keeps the ~20 call sites in `forward_pass` unchanged while the
    /// actual resolution logic lives in `weights.rs`.
    /// The vision encoder on the compute device, loading it on first use.
    pub(crate) fn vision_encoder_on_device(&self) -> Result<std::sync::Arc<VisionEncoder>> {
        let mut slot = self.vision_encoder.lock();
        if let Some(enc) = slot.as_ref() {
            return Ok(enc.clone());
        }
        let src = self.vision_src.as_ref().ok_or_else(|| anyhow!("this model has no usable vision encoder"))?;
        println!("  [mmproj] loading vision encoder onto the device (first image request)");
        let enc = std::sync::Arc::new(
            VisionEncoder::load(src, &self.device).context("loading the vision encoder onto the device")?,
        );
        *slot = Some(enc.clone());
        Ok(enc)
    }

    /// The audio encoder on the compute device, loading it on first use.
    pub(crate) fn audio_encoder_on_device(&self) -> Result<std::sync::Arc<AudioEncoder>> {
        let mut slot = self.audio_encoder.lock();
        if let Some(enc) = slot.as_ref() {
            return Ok(enc.clone());
        }
        let src = self.audio_src.as_ref().ok_or_else(|| anyhow!("this model has no usable audio encoder"))?;
        println!("  [mmproj] loading audio encoder onto the device (first audio request)");
        let enc = std::sync::Arc::new(
            AudioEncoder::load(src, &self.device).context("loading the audio encoder onto the device")?,
        );
        *slot = Some(enc.clone());
        Ok(enc)
    }
}
