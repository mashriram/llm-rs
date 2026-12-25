//! Token embedding and multimodal (vision/audio) embedding splicing.

use super::super::*;
use super::step::{RangeState, Step};

impl CandleBackend {
    /// Rows `ids` (any shape) of an embedding table as `[ids, dim]` on the
    /// compute device, read where the table lives.
    pub(super) fn lookup_rows(&self, table: &str, ids: &Tensor, local_cache: &mut HashMap<String, Tensor>) -> Result<Tensor> {
        let ids = ids.flatten_all()?;
        if let Some(t) = self.host_tables.get(table) {
            return Ok(t.rows(&ids.to_vec1::<u32>()?)?.to_device(&self.device)?);
        }
        let blocks = self.qmatmul_cache.lock().get(table).cloned();
        if let Some(blocks) = blocks {
            return Ok(blocks.embedding(&ids)?.to_device(&self.device)?);
        }
        let t = self.get_weight(table, local_cache)?;
        Ok(t.index_select(&ids.to_device(t.device())?, 0)?.to_device(&self.device)?)
    }

    pub(super) fn exec_embed(
        &self,
        st: &Step<'_>,
        rs: &mut RangeState<'_>,
        ctx: &mut ExecContext,
        _idx: usize,
        op: &Operator,
    ) -> Result<()> {
        let Step { batch, meta, dev, image_seqs, audio_seqs, media_pre_divide, .. } = *st;
        let RangeState { local_cache, visual_segs, visual_grids, audio_segs, media_spans, .. } = rs;
        match op {
            Operator::Embed { input_ids, weight, output } => {
                let ids = ctx.get(input_ids)?;
                let (b_sz, seq_len) = ids.dims2()?;
                let rows = self.lookup_rows(weight, &ids, local_cache)?;
                let out = rows.reshape((b_sz, seq_len, rows.dim(1)?))?;
                let out = if st.adapters.is_empty() { out } else { self.adapter_embed(st.adapters, weight, &ids, out)? };
                // Normalize to compute_dtype at the embedding stage so all downstream
                // activations flow in a consistent dtype (avoids F32/F16 mix from GGUF dequant)
                let out = if out.dtype() != self.compute_dtype {
                    out.to_dtype(self.compute_dtype)?
                } else {
                    out
                };
                ctx.insert(output.clone(), out);
            }
            Operator::VisualEmbed { pixel_values: _, output } => {
                let hidden = meta.hidden_dim;
                if visual_segs.is_empty() && !image_seqs.is_empty() {
                    let enc = self.vision_encoder_on_device()?;
                    let sizing = meta.image_sizing.ok_or_else(|| anyhow!("this model takes no images"))?;
                    for (si, sources) in image_seqs {
                        let mut encoded = Vec::with_capacity(sources.len());
                        for src in sources.iter() {
                            let img = crate::backends::vision::decode_image(src)
                                .with_context(|| format!("sequence {}", batch.seq_ids[*si]))?;
                            let (w, h) = (img.width() as usize, img.height() as usize);
                            let px = crate::backends::vision::image_tensor(&img, sizing.target(w, h), enc.image_mean, enc.image_std, &dev)?;
                            encoded.push(enc.encode(&px.to_dtype(self.compute_dtype)?)?);
                            visual_grids.push(sizing.grid(w, h));
                        }
                        visual_segs.push((*si, encoded));
                    }
                }
                let out = match visual_segs.first().and_then(|(_, v)| v.first()) {
                    Some(t) => t.clone(),
                    None => Tensor::zeros((1, 1, hidden), self.compute_dtype, &self.device)?,
                };
                ctx.insert(output.clone(), out);
            }
            Operator::SpliceTensors { text_embeds, visual_embeds: _, output } => {
                let t_emb = ctx.get(text_embeds)?;
                // See `media_pre_divide` above for when embed_scale is cancelled.
                let (out, spans) = crate::backends::multimodal::splice_media(
                    &t_emb, &batch.token_ids, &batch.cu_seqlens, &visual_segs, "image", media_pre_divide,
                )?;
                if self.mrope.is_some() {
                    let mut grids = self.image_grids.lock();
                    let mut sizes = visual_grids.iter();
                    for (si, images) in visual_segs.iter() {
                        let (lo, hi) = (batch.cu_seqlens[*si] as usize, batch.cu_seqlens[*si + 1] as usize);
                        let offset = st.kv_cache.get_seq_len(batch.seq_ids[*si]);
                        let of_seq = spans.iter().filter(|(start, _)| (lo..hi).contains(start));
                        let of_seq = of_seq.zip(sizes.by_ref().take(images.len())).map(|(&(start, n), size)| {
                            let (rows, cols) = size.filter(|(r, c)| r * c == n).ok_or_else(|| anyhow!("{n} image embeddings form no grid"))?;
                            Ok(crate::backends::attention::ImageGrid { start: offset + start - lo, rows, cols })
                        });
                        let new: Vec<_> = of_seq.collect::<Result<_>>()?;
                        // Keep images of earlier steps of this sequence.
                        let all = grids.entry(batch.seq_ids[*si]).or_default();
                        all.retain(|g| g.start < offset);
                        all.extend(new);
                    }
                }
                media_spans.extend(spans);
                ctx.insert(output.clone(), out);
            }
            Operator::AudioEmbed { audio_values: _, output } => {
                let hidden = meta.hidden_dim;
                if audio_segs.is_empty() && !audio_seqs.is_empty() {
                    let enc = self.audio_encoder_on_device()?;
                    for (si, sources) in audio_seqs {
                        let mut encoded = Vec::with_capacity(sources.len());
                        for src in sources.iter() {
                            let (mel, valid_frames) = crate::backends::audio::load_audio(src, &dev, enc.architecture)
                                .with_context(|| format!("sequence {}: failed to load audio {}", batch.seq_ids[*si], src.describe()))?;
                            encoded.push(enc.encode(&mel.to_dtype(self.compute_dtype)?, valid_frames)?);
                        }
                        audio_segs.push((*si, encoded));
                    }
                }
                let out = match audio_segs.first().and_then(|(_, v)| v.first()) {
                    Some(t) => t.clone(),
                    None => Tensor::zeros((1, 1, hidden), self.compute_dtype, &self.device)?,
                };
                ctx.insert(output.clone(), out);
            }
            Operator::SpliceAudioTensors { text_embeds, audio_embeds: _, output } => {
                let t_emb = ctx.get(text_embeds)?;
                let (out, spans) = crate::backends::multimodal::splice_media(
                    &t_emb, &batch.token_ids, &batch.cu_seqlens, &audio_segs, "audio", media_pre_divide,
                )?;
                media_spans.extend(spans);
                ctx.insert(output.clone(), out);
            }
            Operator::DeepStackFuse { input, layer_idx, output } => {
                let in_t = ctx.get(input)?;
                let hidden_dim = meta.hidden_dim;
                // Position of this layer among the DeepStack layers.
                let ds_idx = meta.is_deepstack_layers.as_ref().and_then(|flags| {
                    if !flags.get(*layer_idx).copied().unwrap_or(false) {
                        return None;
                    }
                    Some(flags[..*layer_idx].iter().filter(|&&f| f).count())
                });
                let out = match ds_idx {
                    Some(idx) if !visual_segs.is_empty() => {
                        // DeepStack features are concatenated after the main
                        // embedding on the channel axis: slice feature `idx`.
                        let feats: Vec<crate::backends::multimodal::SeqMedia> = visual_segs
                            .iter()
                            .map(|(si, es)| {
                                let v = es
                                    .iter()
                                    .map(|e| e.narrow(2, (1 + idx) * hidden_dim, hidden_dim))
                                    .collect::<candle_core::Result<Vec<_>>>()?;
                                Ok((*si, v))
                            })
                            .collect::<Result<_>>()?;
                        crate::backends::multimodal::splice_media(
                            &in_t, &batch.token_ids, &batch.cu_seqlens, &feats, "image", None,
                        )?.0
                    }
                    _ => in_t.clone(),
                };
                ctx.insert(output.clone(), out);
            }
            other => return Err(anyhow!("exec_embed: operator routed to the wrong family: {other:?}")),
        }
        Ok(())
    }
}
