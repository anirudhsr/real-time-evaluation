import json
import threading
import time
import os
import uuid
import datetime
import base64
from contextlib import asynccontextmanager
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Path
from pydantic import BaseModel, Field, ValidationError
from openai import OpenAI, APIError

import oci.config
import oci.streaming
import oci.signer
from oci.streaming.models import PutMessagesDetails, PutMessagesDetailsEntry, CreateCursorDetails
from oci.exceptions import ServiceError, ConfigFileNotFound, ProfileNotFound
from oci.auth.signers import SecurityTokenSigner

# --- Configuration ---
STREAM_OCID = "ocid1.stream.oc1.iad.amaaaaaaismguuqaopik4y6xekkd4ocmcky5yuu62na4ue5g4cexltxwjdma"
STREAM_ENDPOINT = "https://cell-1.streaming.us-ashburn-1.oci.oraclecloud.com"

# Consumer Configuration
CURSOR_TYPE = "LATEST"  # Where to start reading: "LATEST", "TRIM_HORIZON", or "AT_TIME"

# Global state variables
streaming_client = None
consumer_thread = None
stop_consumer = threading.Event()
openai_client = None


# --- Data Models ---

class LLMScores(BaseModel):
    """The structured output expected from the evaluation LLM."""
    faithfulness_score: float = Field(..., description="Score from 0.0 (Hallucination) to 1.0 (Faithful).")
    faithfulness_reasoning: str = Field(..., description="Explain why the response is faithful or not.")
    relevance_score: float = Field(..., description="Score from 0.0 (Irrelevant) to 1.0 (Highly Relevant).")
    relevance_reasoning: str = Field(...,
                                     description="Explain why the response is relevant or not to the user's query and history.")


class EvaluationEvent(BaseModel):
    """Full message payload, matching the required structure."""
    event_id: Optional[str]
    timestamp: Optional[str]
    user_id: str
    model_name: str
    user_query: str
    agent_response: str
    user_feedback_binary: str = Field(..., pattern="^(LIKE|DISLIKE)$")
    # Added conversation_history back to Pydantic model for full context
    conversation_history: List[str] = Field(default_factory=list)


# --- LLM Prompt Definitions (Unchanged) ---

LLM_SYSTEM_INSTRUCTION = """
You are a world-class, impartial Quality Assurance (QA) evaluator for an OCI Support Chatbot.
Your task is to analyze an agent's response based ONLY on the provided user query and conversation history.
You MUST output your analysis as a single, valid JSON object that strictly adheres to the specified JSON schema.
The JSON object MUST be a flat structure with exactly four keys:
- 'faithfulness_score' (float, 0.0 to 1.0)
- 'faithfulness_reasoning' (string)
- 'relevance_score' (float, 0.0 to 1.0)
- 'relevance_reasoning' (string)
Do NOT include any nesting, preamble, commentary, or text outside of the JSON block.

Metrics to score (0.0 to 1.0):
1. FAITHFULNESS (Accuracy/Hallucination): Is the agent_response factually accurate and grounded in common OCI documentation or knowledge?
2. RELEVANCE: Does the agent_response directly address the user's last user_query in the context of the conversation_history?
"""

LLM_USER_QUERY_TEMPLATE = """
--- CONVERSATION HISTORY (for context) ---
{conversation_history}

--- LATEST USER QUERY (the prompt for the agent response) ---
{user_query}

--- AGENT RESPONSE (the content to be scored) ---
{agent_response}

--- SCORING TASK ---
Please output a JSON object containing the scores and reasoning for Faithfulness and Relevance, based only on the text provided above.
"""


# --- OCI and OpenAI Initialization Functions ---

def initialize_oci_client():
    """Initializes the OCI Streaming client using default configuration or token signer."""
    global streaming_client
    if streaming_client is not None:
        return streaming_client

    try:
        # Default profile name for OCI config file
        profile_name = 'default'
        config = oci.config.from_file(profile_name=profile_name)

        if "security_token_file" in config:
            token_file = config["security_token_file"]
            with open(token_file, "r") as f:
                token = f.read()
            private_key = oci.signer.load_private_key_from_file(config["key_file"])
            signer = SecurityTokenSigner(token, private_key)
            streaming_client = oci.streaming.StreamClient(signer=signer, config=config,
                                                          service_endpoint=STREAM_ENDPOINT)
        else:
            streaming_client = oci.streaming.StreamClient(config=config, service_endpoint=STREAM_ENDPOINT)

        print("OCI Streaming client initialized successfully.")
        return streaming_client

    except (ConfigFileNotFound, ProfileNotFound) as e:
        raise Exception(f"OCI Authentication/Config Error. Check ~/.oci/config and IAM Policies: {e}")
    except Exception as e:
        raise Exception(f"Failed to initialize OCI Streaming Client: {e}")


def initialize_openai_client():
    """Initializes the OpenAI client."""
    global openai_client
    try:
        openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url="https://eh4f5kuerwpmsgztdrrpd2ozti.apigateway.us-chicago-1.oci.customer-oci.com/mg1/genai/od/openai/gpto3-175B-200K/v1")
        print("OpenAI client initialized.")
    except Exception as e:
        print(f"WARNING: Failed to initialize OpenAI client. Ensure OPENAI_API_KEY is set. Error: {e}")


# --- Producer Logic ---

def publish_event_to_stream(event: EvaluationEvent):
    """Serializes, encodes, and pushes the event to the OCI Stream."""
    client = initialize_oci_client()

    event_json = event.json(exclude_none=True)
    encoded_value = base64.b64encode(event_json.encode()).decode()
    encoded_key = base64.b64encode(event.event_id.encode()).decode()

    message_entry = PutMessagesDetailsEntry(
        key=encoded_key,
        value=encoded_value
    )

    put_messages_details = PutMessagesDetails(messages=[message_entry])
    print(f"[{event.event_id[:8]}] Publishing to stream: {STREAM_OCID}...")

    try:
        response = client.put_messages(
            stream_id=STREAM_OCID,
            put_messages_details=put_messages_details
        )

        result_data = response.data
        if result_data.failures > 0:
            failure_detail = result_data.entries[0].error_message
            raise HTTPException(status_code=500, detail=f"OCI Stream publish failed: {failure_detail}")

        return response

    except oci.exceptions.ServiceError as e:
        print(f"OCI Service Error: {e}")
        raise HTTPException(status_code=500, detail=f"OCI Service Error: {e.code}")
    except Exception as e:
        print(f"General Publishing Error: {e}")
        raise HTTPException(status_code=500, detail=f"General Publishing Error: {e}")


def generate_sample_payload(feedback_type: str) -> EvaluationEvent:
    """Generates a complete EvaluationEvent payload for testing."""
    event_id = str(uuid.uuid4())
    timestamp = datetime.datetime.now().isoformat()

    return EvaluationEvent(
        event_id=event_id,
        timestamp=timestamp,
        user_id=f"hackathon_user_{event_id[:8]}",
        model_name="GPT-4o-Support-Agent-v2",
        user_query="I need to configure FastConnect for my VCN. What are the key steps?",
        agent_response="The key steps for FastConnect setup are: 1) Create a CPE, 2) Create a Dynamic Routing Gateway (DRG), 3) Attach the DRG to your VCN, and 4) Create a FastConnect Virtual Circuit in the Console.",
        user_feedback_binary=feedback_type,
        conversation_history=[
            "User: Hi, I'm setting up a hybrid cloud connection.",
            "Agent: I can help with OCI networking, are you using FastConnect or VPN?",
            "User: I need to configure FastConnect for my VCN. What are the key steps?"
        ]
    )


# --- Evaluator Logic ---

def process_and_score_event(event: EvaluationEvent) -> LLMScores:
    """
    Core function to prepare data and perform LLM evaluation.
    """
    global openai_client

    # Format the conversation history into a single string
    history_str = "\n".join(event.conversation_history)

    # Inject data into the User Query Template
    formatted_user_query = LLM_USER_QUERY_TEMPLATE.format(
        conversation_history=history_str,
        user_query=event.user_query,
        agent_response=event.agent_response
    )

    if not openai_client:
        print(f"[{event.event_id[:8]}] ERROR: OpenAI client is not initialized. Cannot perform LLM evaluation.")
        raise Exception("OpenAI client is not initialized. Cannot perform LLM evaluation.")

    print(f"[{event.event_id[:8]}] Sending to LLM for scoring...")

    try:
        completion = openai_client.chat.completions.create(
            model="gpt-5",
            messages=[
                {"role": "system", "content": LLM_SYSTEM_INSTRUCTION},
                {"role": "user", "content": formatted_user_query}
            ],
            response_format={"type": "json_object"},
            temperature=0.0
        )

        llm_output_text = completion.choices[0].message.content
        llm_output_dict = json.loads(llm_output_text)
        llm_scores = LLMScores(**llm_output_dict)

    except APIError as e:
        print(f"[{event.event_id[:8]}] OpenAI API Error: {e}")
        raise Exception(f"Failed to get score from LLM due to API error: {e}")
    except json.JSONDecodeError:
        print(f"[{event.event_id[:8]}] LLM output was not valid JSON: {llm_output_text}")
        raise Exception("LLM failed to return a valid JSON object.")
    except Exception as e:
        print(f"[{event.event_id[:8]}] An unexpected error occurred during LLM processing: {e}")
        raise Exception(f"LLM processing failed: {e}")

    print(
        f"[{event.event_id[:8]}] SCORES: F={llm_scores.faithfulness_score}, R={llm_scores.relevance_score} (User Feedback: {event.user_feedback_binary})")

    # 5. (Future Step) Publish the scores to OCI Monitoring/Grafana here
    # Placeholder for the next step!

    return llm_scores


def create_cursor(client: oci.streaming.StreamClient) -> str:
    """Creates a cursor for the consumer."""
    cursor_details = CreateCursorDetails(
        partition="0",
        type=CURSOR_TYPE,
    )
    try:
        response = client.create_cursor(STREAM_OCID, cursor_details)
        print("Cursor created successfully")
        return response.data.value
    except ServiceError as e:
        print(f"Error creating cursor: {e.code} - {e.message}")
        raise


def stream_consumer_loop():
    """Continuously consumes messages from the OCI Stream."""
    try:
        client = initialize_oci_client()
        current_cursor = create_cursor(client)
        print(f"\n--- OCI Stream Consumer Started (Polling Stream: {STREAM_OCID[:20]}...) ---")

    except Exception as e:
        print(f"FATAL: Consumer setup failed. Cannot start stream consumer: {e}")
        return

    # New retry variables for persistent cursor errors
    cursor_retry_count = 0
    MAX_CURSOR_RETRIES = 3

    while not stop_consumer.is_set():
        try:
            get_messages_response = client.get_messages(
                STREAM_OCID,
                current_cursor,
                limit=10
            )

            messages = get_messages_response.data

            if messages:
                print(f"Fetched {len(messages)} new message(s).")
                for message in messages:
                    try:
                        # 2. Decode and validate message format (JSONDecodeError/ValidationError)
                        decoded_data = base64.b64decode(message.value).decode('utf-8')
                        event_dict = json.loads(decoded_data)
                        event = EvaluationEvent(**event_dict)

                        # 4. Process the message and score
                        try:
                            # CRITICAL FIX: Wrap scoring to prevent cursor stall
                            process_and_score_event(event)
                        except Exception as score_e:
                            # Log the scoring failure but allow the 'for' loop to continue.
                            # The message is skipped but the consumer is allowed to advance its cursor.
                            print(f"WARNING: Message {event.event_id[:8]} skipped due to scoring error: {score_e}")

                    except (json.JSONDecodeError, ValidationError) as e:
                        print(f"Error processing message payload (Skipping): {e}")

                # 6. Update the cursor to the next batch
                # This line is now guaranteed to execute after the 'for' loop finishes,
                # even if individual messages failed scoring.
                current_cursor = get_messages_response.opc_next_cursor

            cursor_retry_count = 0
            # Wait for 1 second before checking for new messages
            stop_consumer.wait(1)

        except AttributeError as e:
            if 'opc_next_cursor' in str(e):
                cursor_retry_count += 1

                if cursor_retry_count >= MAX_CURSOR_RETRIES:
                    print(
                        f"FATAL OCI Cursor Error: Failed to retrieve next cursor {MAX_CURSOR_RETRIES} times. Attempting to recreate cursor...")
                    try:
                        # Attempt to recover by creating a new cursor, effectively skipping a persistent error range
                        current_cursor = create_cursor(client)
                        cursor_retry_count = 0  # Reset counter after successful recovery attempt
                        print("Cursor successfully recreated. Continuing loop.")
                    except Exception as reset_e:
                        print(f"CRITICAL: Failed to recreate cursor: {reset_e}. Will retry in 5s.")
                        # If cursor recreation fails, the count is reset, and we rely on the main loop's wait/retry.
                        cursor_retry_count = 0  # Resetting to prevent immediate re-recreation attempt
                else:
                    print(
                        f"OCI Error: Failed to retrieve next cursor (Retry {cursor_retry_count}/{MAX_CURSOR_RETRIES}). Retrying in 5s...")

            else:
                print(f"Unexpected AttributeError in consumer loop: {e}. Retrying in 5s...")
            time.sleep(5)
        except ServiceError as e:
            print(f"OCI Service Error during consumption: {e.message}. Retrying in 5s...")
            time.sleep(5)
        except Exception as e:
            print(f"Unexpected error in consumer loop: {e}. Retrying in 5s...")
            time.sleep(5)

    print("\n--- OCI Stream Consumer Stopped. ---")


# --- FastAPI Lifespan (Starts/Stops Consumer Thread) ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Handles startup and shutdown events for the application, starting the OCI consumer thread.
    """
    global consumer_thread

    # --- Startup ---
    initialize_openai_client()
    try:
        initialize_oci_client()
    except Exception as e:
        print(f"CRITICAL OCI CLIENT ERROR: {e}")
        # Allow the app to run without the consumer if OCI client fails setup
        yield
        return

    # Start the consumer thread only if OCI client initialized successfully
    consumer_thread = threading.Thread(target=stream_consumer_loop, daemon=True)
    consumer_thread.start()

    print("FastAPI Startup Complete. Background consumer is running.")
    yield

    # --- Shutdown ---
    global stop_consumer
    stop_consumer.set()
    if consumer_thread and consumer_thread.is_alive():
        consumer_thread.join(timeout=5)

    print("FastAPI Shutdown Complete. Consumer thread stopped.")


# --- FastAPI Application Setup (MUST use lifespan) ---

app = FastAPI(
    title="VERITAS - Real Time Evaluation",
    description="Generates Evaluation Events and pushes them to OCI Streaming Service.",
    lifespan=lifespan
)


# --- Producer Endpoint ---

@app.post('/produce/{feedback_type}')
def produce_message(feedback_type: str = Path(..., pattern="^(LIKE|DISLIKE)$", description="User feedback type")):
    """
    Generates a sample EvaluationEvent with the specified feedback (LIKE or DISLIKE)
    and publishes it directly to the configured OCI Stream.
    """
    try:
        event = generate_sample_payload(feedback_type.upper())
        response = publish_event_to_stream(event)
        published_entry = response.data.entries[0]

        return {
            "status": "success",
            "message": "Event published to OCI Stream",
            "event_id": event.event_id,
            "partition": published_entry.partition,
            "offset": published_entry.offset,
            "stream_ocid": STREAM_OCID
        }
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Evaluator Endpoint (For Direct Testing) ---

@app.post('/evaluate')
async def evaluate_message_direct(event: EvaluationEvent):
    """
    Direct endpoint for testing. In production, messages should come from the stream.
    """
    try:
        llm_scores = process_and_score_event(event)

        return {
            "status": "evaluated_direct",
            "event_id": event.event_id,
            "agent_model": event.model_name,
            "user_feedback": event.user_feedback_binary,
            "llm_scores": llm_scores
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


if __name__ == '__main__':
    print(f"*** VERITAS Evaluation Pipeline running on http://127.0.0.1:6000 ***")
    print("Producer API: /produce/{LIKE|DISLIKE}")
    print("Background consumer thread will start automatically.")
    uvicorn.run(app, host="0.0.0.0", port=6000)
