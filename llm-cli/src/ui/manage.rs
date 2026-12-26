//! The page's chats and tools from the command line.

use std::path::PathBuf;

use anyhow::{Context, Result};
use serde_json::Value;

use super::{mcp::Tools, store::Store};
use crate::models::data_dir;

#[derive(clap::Subcommand, Debug)]
pub enum Chats {
    /// List saved chats, newest first
    List,
    /// Print one chat
    Show { id: i64 },
    /// Delete one chat
    Rm { id: i64 },
}

#[derive(clap::Subcommand, Debug)]
pub enum ToolsCommand {
    /// List the tools added, and those that can be
    List,
    /// Add a tool from the list
    Add {
        id: String,
        /// Folder the tool may use, for those that need one
        #[arg(long)]
        folder: Option<PathBuf>,
    },
    /// Turn a tool on
    On { id: String },
    /// Turn a tool off
    Off { id: String },
    /// Remove a tool
    Rm { id: String },
}

pub fn chats(command: Chats, file: Option<PathBuf>) -> Result<()> {
    let store = Store::open(&file.map_or_else(|| data_dir().map(|d| d.join("chats.sqlite")), Ok)?)?;
    let messages = |id| store.messages(id).and_then(|m| if m.is_empty() { Err(anyhow::anyhow!("there is no chat {id}")) } else { Ok(m) });
    match command {
        Chats::List => {
            for c in store.chats()? {
                println!("{:>5}  {}  ({})", c.id, c.title.replace('\n', " "), c.model);
            }
        }
        Chats::Show { id } => {
            for m in messages(id)? {
                println!("[{}]", m.role);
                for call in m.extra.as_ref().and_then(|e| e["tool_calls"].as_array()).into_iter().flatten() {
                    println!("calls {} {}", call["function"]["name"].as_str().unwrap_or("?"), call["function"]["arguments"].as_str().unwrap_or(""));
                }
                for f in m.extra.iter().filter_map(|e| e["files"].as_array()).flatten() {
                    println!("[{}: {}]", f["kind"].as_str().unwrap_or("file"), f["name"].as_str().unwrap_or(""));
                }
                println!("{}\n", m.content);
            }
        }
        Chats::Rm { id } => {
            messages(id)?;
            store.delete(id)?;
            println!("Deleted chat {id}");
        }
    }
    Ok(())
}

pub fn tools(command: ToolsCommand) -> Result<()> {
    let tools = Tools::new(data_dir()?.join("mcp.json"));
    let text = |v: &Value, key: &str| v[key].as_str().unwrap_or_default().to_string();
    match command {
        ToolsCommand::List => {
            let v = tools.view()?;
            if let Some(e) = v["error"].as_str() {
                anyhow::bail!("{e}");
            }
            for s in v["servers"].as_array().into_iter().flatten() {
                println!("{:<10} {:<4} {}", text(s, "name"), if s["on"] == true { "on" } else { "off" }, text(s, "from"));
            }
            println!("\nCan be added:");
            for o in v["offers"].as_array().into_iter().flatten() {
                println!("{:<10} {}", text(o, "id"), text(o, "about"));
            }
            println!("\nOther MCP servers go into {}", text(&v, "file"));
        }
        ToolsCommand::Add { id, folder } => {
            let folder = folder.map(|f| f.canonicalize().with_context(|| format!("no folder {}", f.display()))).transpose()?;
            tools.write_offer(&id, folder.as_deref().and_then(|f| f.to_str()))?;
            println!("Added {id}; `llm ui` downloads it when it next starts or shows its tools");
        }
        ToolsCommand::On { id } => tools.write_state(&id, Some(true))?,
        ToolsCommand::Off { id } => tools.write_state(&id, Some(false))?,
        ToolsCommand::Rm { id } => tools.write_state(&id, None)?,
    }
    Ok(())
}
