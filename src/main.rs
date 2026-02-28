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

    // Build conversation history
    let mut messages: Vec<Value> = vec![json!({
        "role": "user",
        "content": args.prompt
    })];

    // Tool definitions
    let tools = json!([{
        "type": "function",
        "function": {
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
    },
    {
      "type": "function",
      "function": {
        "name": "Write",
        "description": "Write content to a file",
        "parameters": {
          "type": "object",
          "required": ["file_path", "content"],
          "properties": {
            "file_path": {
              "type": "string",
              "description": "The path of the file to write to"
            },
            "content": {
              "type": "string",
              "description": "The content to write to the file"
            }
          }
        }
      }
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command",
            "parameters": {
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {
                "type": "string",
                "description": "The command to execute"
                }
            }
            }
        }
    }]);

    // Loop to handle multi-turn conversations with tool calls
    loop {
        let response: Value = client
            .chat()
            .create_byot(json!({
                "messages": messages,
                "model": model_name,
                "tools": tools,
            }))
            .await?;

        let message = &response["choices"][0]["message"];

        // Handle tool calls
        if let Some(tool_calls) = message["tool_calls"].as_array() {
            // Add assistant's message with tool_calls to history
            messages.push(message.clone());

            for tool_call in tool_calls {
                let name = tool_call["function"]["name"].as_str();
                let args_str = tool_call["function"]["arguments"].as_str();
                let tool_call_id = tool_call["id"].as_str().unwrap_or("unknown");

                if name == Some("Read")
                    && let Some(args_json) = args_str
                    && let Ok(arguments) = serde_json::from_str::<Value>(args_json)
                    && let Some(file_path) = arguments["file_path"].as_str()
                {
                    let result = match std::fs::read_to_string(file_path) {
                        Ok(contents) => contents,
                        Err(e) => format!("Error reading file: {}", e),
                    };

                    // Send tool result back to the model
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": result
                    }));
                }
                if name == Some("Write")
                    && let Some(args_json) = args_str
                    && let Ok(arguments) = serde_json::from_str::<Value>(args_json)
                    && let Some(file_path) = arguments["file_path"].as_str()
                    && let Some(content) = arguments["content"].as_str()
                {
                    let result = match std::fs::write(file_path, content) {
                        Ok(_) => "File written successfully".to_string(),
                        Err(e) => format!("Error writing file: {}", e),
                    };

                    // Send tool result back to the model
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": result
                    }));
                }
                if name == Some("Bash")
                    && let Some(args_json) = args_str
                    && let Ok(arguments) = serde_json::from_str::<Value>(args_json)
                    && let Some(command) = arguments["command"].as_str()
                {
                    let output = std::process::Command::new("sh")
                        .arg("-c")
                        .arg(command)
                        .output();

                    let result = match output {
                        Ok(output) => {
                            if output.status.success() {
                                String::from_utf8_lossy(&output.stdout).to_string()
                            } else {
                                format!(
                                    "Command failed: {}",
                                    String::from_utf8_lossy(&output.stderr)
                                )
                            }
                        }
                        Err(e) => format!("Error executing command: {}", e),
                    };

                    // Send tool result back to the model
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": result
                    }));
                }
            }

            // Continue the loop to get model's response after tool execution
            continue;
        }

        // No tool calls - print final response and exit loop
        if let Some(content) = message["content"].as_str()
            && !content.is_empty()
        {
            println!("{}", content);
        }

        break;
    }

    Ok(())
}
