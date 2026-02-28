use async_openai::{Client, config::OpenAIConfig};
use clap::Parser;
use serde_json::{Value, json};
use std::{env, process};

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'p', long)]
    prompt: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let api_key = env::var("OPENROUTER_API_KEY").unwrap_or_else(|_| {
        eprintln!("OPENROUTER_API_KEY is not set");
        process::exit(1);
    });

    let model_name = env::var("OPENROUTER_MODEL_NAME")
        .unwrap_or_else(|_| "anthropic/claude-haiku-4.5".to_string());

    let config = OpenAIConfig::new()
        .with_api_base(base_url)
        .with_api_key(api_key);

    let client = Client::with_config(config);

    #[allow(unused_variables)]
    let response: Value = client
        .chat()
        .create_byot(json!({
            "messages": [
                {
                    "role": "user",
                    "content": args.prompt
                }
            ],
            "model": model_name,
            "tools": [
                {
                    "type": "function",
                    "function":{
                        "name": "Read",
                        "description": "Read and return the content of a file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path to the file to read"
                                }
                            },
                            "required": ["file_path"]
                        }
                    }
                }
            ]
        }))
        .await?;

    eprintln!("Logs from your program will appear here!");

    let message = &response["choices"][0]["message"];

    // Handle tool calls
    if let Some(tool_calls) = message["tool_calls"].as_array() {
        for tool_call in tool_calls {
            let name = tool_call["function"]["name"].as_str();
            let args_str = tool_call["function"]["arguments"].as_str();

            if name == Some("Read")
                && let Some(args_json) = args_str
                && let Ok(arguments) = serde_json::from_str::<Value>(args_json)
                && let Some(file_path) = arguments["file_path"].as_str()
            {
                match std::fs::read_to_string(file_path) {
                    Ok(contents) => print!("{}", contents),
                    Err(e) => eprintln!("Error reading file: {}", e),
                }
            }
        }
    }

    // Also print content if present (models can return both)
    if let Some(content) = message["content"].as_str()
        && !content.is_empty()
    {
        println!("{}", content);
    }

    Ok(())
}
