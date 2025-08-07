## API Reference

This document describes the public Python APIs, classes, and UI components exposed by `doc2image`, with concise examples and usage guidance.

- Project version: 0.1.0
- Python: >= 3.12

### Environment requirements

- Set a database URL before using the Python API:
  ```python
  import os
  os.environ["DATABASE_URL"] = "sqlite:///./data/doc2image.db"
  ```
- To use OpenAI models, set `OPENAI_API_KEY`.
- To use Ollama locally, ensure an Ollama server is running and (optionally) set `OLLAMA_BASE_URL` (e.g., `http://localhost:11434`).

---

## Module: `doc2image.api`
High-level, database-backed functions for managing providers/models and running the document-to-prompts pipeline.

### setup_llm_providers()
Ensures the database contains the supported provider list at startup.

```python
from doc2image import api
api.setup_llm_providers()  # usually called automatically on import
```

### get_llm_providers() -> list[str]
Returns supported provider names (e.g., `["OpenAI"]`, with `"Ollama"` included if available).

### get_available_doc_formats() -> list[str]
Returns upload formats supported by the parser layer.

### get_provider_api_key(session, provider_name) -> str | None
Fetch provider API key stored in DB.

### update_provider_api_key(session, provider_name, api_key) -> None
Persist provider API key in DB.

### get_available_providers(session) -> list[str]
Returns providers marked as `available=True` in DB.

### get_summary_by_id(session, summary_id) -> DocumentSummarySession | None
Load a specific document summary session by id.

### add_llm_model(session, model_name, provider_name, api_key, available=True) -> LlmModel
Registers a model with a provider and validates/pulls it via the provider API.
- OpenAI: verifies `model_name` exists and API key is valid.
- Ollama: pulls the model via the local Ollama server.

### get_all_llm_models(session) -> list[LlmModel]
List all known models.

### summerize_document(...) -> DocumentSummarySession
Splits a document, summarizes chunks, and produces a global summary; persists rows in the database.

Parameters (abridged):
- document parsing: `document_path`, `chunk_size`, `chunk_overlap`, `separators`, `is_separator_regex`, `keep_separator`, `strip_whitespace`
- LLM: `llm_api_key`, `llm_model_name`, `llm_temperature`, `llm_top_p`, `llm_top_k`, `llm_provider`
- sizes: `max_document_summary_size`, `max_chunk_summary_size`
- prompts: `summarize_chunk_prompt_messages`, `summarize_chunk_prompt_parameters`, `generate_document_summary_prompt_messages`, `generate_document_summary_prompt_parameters`

Returns a persisted `DocumentSummarySession` with `chunk_summaries`.

### generate_image_prompts(...) -> ImagePromptsSession
Generates image prompts for a given `DocumentSummarySession` and persists them.

Parameters (abridged):
- linking: `summary_session`, `document_path`, `document_summary`
- generation: `total_prompts_to_generate`, `llm_api_key`, `llm_model_name`, `llm_temperature`, `llm_top_p`, `llm_top_k`, `provider_name`
- prompts: `generate_image_prompts_prompt_messages`, `generate_image_prompts_prompt_parameters`

### get_all_document_summary_sessions(session) -> list[DocumentSummarySession]
List all summary sessions.

### Quick programmatic pipeline example
```python
import os
from doc2image import api
from doc2image.database import database_session_decorator

# Required environment
os.environ.setdefault("DATABASE_URL", "sqlite:///./data/doc2image.db")
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]

@database_session_decorator
def run_end_to_end(session):
    # Ensure providers exist
    api.setup_llm_providers()

    # Register an OpenAI model (once)
    api.update_provider_api_key(session, "OpenAI", OPENAI_API_KEY)
    api.add_llm_model(session, model_name="gpt-4o-mini", provider_name="OpenAI", api_key=OPENAI_API_KEY)

    # Define prompts
    summarize_chunk_prompt = {
        "parameters": ["chunk_text", "max_chunk_summary_size", "chunks_summaries"],
        "messages": [
            {"role": "system", "content": "You summarize document chunks in under {max_chunk_summary_size} characters. Prior summaries: {chunks_summaries}"},
            {"role": "user", "content": "{chunk_text}"},
        ],
    }
    generate_document_summary_prompt = {
        "parameters": ["chunks_summaries", "max_document_summary_size"],
        "messages": [
            {"role": "system", "content": "Write a concise global summary in under {max_document_summary_size} characters."},
            {"role": "user", "content": "{chunks_summaries}"},
        ],
    }
    generate_image_prompts_prompt = {
        "parameters": ["document_summary", "total_prompts_to_generate"],
        "messages": [
            {"role": "system", "content": "Create {total_prompts_to_generate} visual image prompts reflecting the summary."},
            {"role": "user", "content": "{document_summary}"},
        ],
    }

    # Summarize the document
    summary_session = api.summerize_document(
        session,
        document_path="/path/to/document.pdf",
        chunk_size=2000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
        is_separator_regex=False,
        keep_separator=False,
        strip_whitespace=True,
        llm_api_key=OPENAI_API_KEY,
        llm_model_name="gpt-4o-mini",
        llm_temperature=0.3,
        llm_top_p=1.0,
        llm_top_k=40,
        llm_provider="OpenAI",
        max_document_summary_size=800,
        max_chunk_summary_size=400,
        summarize_chunk_prompt_messages=summarize_chunk_prompt["messages"],
        summarize_chunk_prompt_parameters=summarize_chunk_prompt["parameters"],
        generate_document_summary_prompt_messages=generate_document_summary_prompt["messages"],
        generate_document_summary_prompt_parameters=generate_document_summary_prompt["parameters"],
    )

    # Generate image prompts
    api.generate_image_prompts(
        session,
        summary_session=summary_session,
        document_path="/path/to/document.pdf",
        document_summary=summary_session.document_summary,
        total_prompts_to_generate=8,
        generate_image_prompts_prompt_messages=generate_image_prompts_prompt["messages"],
        generate_image_prompts_prompt_parameters=generate_image_prompts_prompt["parameters"],
        llm_api_key=OPENAI_API_KEY,
        llm_model_name="gpt-4o-mini",
        llm_temperature=0.7,
        llm_top_p=0.9,
        llm_top_k=40,
        provider_name="OpenAI",
    )

run_end_to_end()
```

---

## Module: `doc2image.pipeline`
Low-level building blocks that run the core LLM steps.

### class DocumentSummarizer
Constructor:
- `llm: BaseLLM`
- `document_chunks: list[str]`
- `max_document_summary_size: int`
- `max_chunk_summary_size: int`
- `summarize_chunk_prompt: Prompt`
- `generate_document_summary_prompt: Prompt`

Methods:
- `run() -> tuple[str, list[str]]`: returns `(document_summary, chunk_summaries)`

Example:
```python
from doc2image.pipeline import DocumentSummarizer
from doc2image.prompt import Prompt
from doc2image.llm import create_llm

llm = create_llm(
    model_name="gpt-4o-mini", temperature=0.3, top_p=1.0, top_k=40,
    provider="OpenAI", api_key=os.environ["OPENAI_API_KEY"],
)

summarizer = DocumentSummarizer(
    llm=llm,
    document_chunks=["chunk 1 text", "chunk 2 text"],
    max_document_summary_size=800,
    max_chunk_summary_size=400,
    summarize_chunk_prompt=Prompt(
        parameters=["chunk_text", "max_chunk_summary_size", "chunks_summaries"],
        messages=[
            {"role": "system", "content": "Summarize under {max_chunk_summary_size} characters."},
            {"role": "user", "content": "{chunk_text}"},
        ],
    ),
    generate_document_summary_prompt=Prompt(
        parameters=["chunks_summaries", "max_document_summary_size"],
        messages=[
            {"role": "system", "content": "Global summary under {max_document_summary_size} characters."},
            {"role": "user", "content": "{chunks_summaries}"},
        ],
    ),
)
summary, chunk_summaries = summarizer.run()
```

### class ImagePromptsGenerator
Constructor:
- `llm: BaseLLM`
- `document_summary: str`
- `total_prompts_to_generate: int`
- `generate_image_prompts_prompt: Prompt`

Methods:
- `run() -> list[str]`: returns the generated prompts list

---

## Module: `doc2image.prompt`

### class Prompt
A lightweight container for message templates.

- `parameters: list[str]`: required parameter names
- `messages: list[dict[str, str]]`: chat messages with Python format placeholders
- `format(values: dict[str, str]) -> list[dict[str, str]]`: validates required parameters and returns formatted messages

Example:
```python
from doc2image.prompt import Prompt

p = Prompt(
    parameters=["name"],
    messages=[{"role": "user", "content": "Hello {name}!"}],
)
msgs = p.format({"name": "Ada"})  # [{"role": "user", "content": "Hello Ada!"}]
```

---

## Module: `doc2image.llm`

### Constants
- `PROVIDERS: list[str]`: e.g., `["OpenAI"]` and includes `"Ollama"` if detected
- `PROVIDER_TO_LLM: dict[str, type[BaseLLM]]`: provider name to implementation

### create_llm(model_name, temperature, top_p, top_k, provider, api_key=None) -> BaseLLM
Factory that instantiates `OpenAILLM` or `OllamaLLM`.

### Base classes and implementations
- `class BaseLLM`: abstract; implements initializer and declares:
  - `generate(messages, output_format=None) -> str | BaseModel`
  - `@staticmethod pull_model(model_name, api_key) -> None`
- `class OpenAILLM(BaseLLM)`: uses OpenAI `Responses API` with optional `output_format` (pydantic model parsing). `pull_model` validates `api_key` and model availability.
- `class OllamaLLM(BaseLLM)`: uses Ollama chat. Supports structured outputs via `model_json_schema()`. `pull_model` pulls models via the local Ollama server. Reads `OLLAMA_BASE_URL`.

Example:
```python
from pydantic import BaseModel
from doc2image.llm import create_llm

class Output(BaseModel):
    text: str

llm = create_llm("gpt-4o-mini", 0.3, 1.0, 40, provider="OpenAI", api_key=os.environ["OPENAI_API_KEY"])
result = llm.generate(
    messages=[{"role": "user", "content": "Return {\"text\": \"hello\"}"}],
    output_format=Output,
)
```

---

## Module: `doc2image.docs`

### AVAILABLE_FORMATS: list[str]
Supported file extensions: `["pdf", "txt", "md", "docx", "py", "json", "yaml", "yml"]`.

### chunkenize_document(document_path, chunk_size, chunk_overlap, separators, is_separator_regex, keep_separator, strip_whitespace) -> list[str]
Parses a file by extension and splits content into chunks using `TextSplitter`.

Example:
```python
from doc2image.docs import chunkenize_document
chunks = chunkenize_document(
    document_path="/path/to/file.pdf",
    chunk_size=2000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""],
    is_separator_regex=False,
    keep_separator=False,
    strip_whitespace=True,
)
```

### Parsers
- `class PdfParser(separator="\n") -> str` via `parse(path)`
- `class DocxParser(separator="\n") -> str` via `parse(path)`
- `class TxtParser(separator="\n") -> str` via `parse(path)`

### TextSplitter
`class TextSplitter(chunk_size, chunk_overlap, separators, is_separator_regex, keep_separator, strip_whitespace)`
- `split_text(text: str) -> list[str]`

---

## Module: `doc2image.database`
ORM models and helpers built on SQLAlchemy.

### database_session_decorator(func)
Context-manages a session and commits upon completion.

Example:
```python
from doc2image.database import database_session_decorator

@database_session_decorator
def do_work(session):
    # use session here
    pass
```

### Models
- `class LlmProvider(id, name, available, api_key, llm_models)`
- `class LlmModel(id, name, available, provider_id, provider, document_summary_sessions, image_prompt_sessions)`
- `class Document(id, name, upload_date, summaries)`
- `class DocumentSummarySession(...)` fields include chunk and LLM settings; relations: `document`, `chunk_summaries`, `image_prompt_sessions`, `llm_model`
- `class ChunkSummary(id, document_summary_session_id, chunk_summary, document_summary)`
- `class ImagePromptsSession(id, document_summary_id, llm_model_id, llm_temperature, llm_top_p, llm_top_k, generation_date, session_time, prompts, document_summary, llm_model)`
- `class ImagePrompt(id, image_prompts_session_id, prompt, image_prompts_session)`

Tip: For local dev, `sqlite:///./data/doc2image.db` is a convenient `DATABASE_URL`.

---

## UI components (`doc2image.ui`)

These functions are used inside the Streamlit application but can be referenced if composing custom pages.

### doc2image.ui.rendering.render_output(session, summary_session_id)
Renders a summary session: model details, prompts table (with download), summary text (with download), and chunk summaries.

Example (in a Streamlit script):
```python
import streamlit as st
from doc2image.ui.rendering import render_output

# Assume you know a session id (e.g., from your own UI)
render_output(123)
```

### doc2image.ui.utils.rerun_with_commit(session)
Commits a session and triggers `st.rerun()`.

### Streamlit pages
- `doc2image/ui/app/pages/1_Generate_images.py`
  - `render_prompt_creation(session)`: main uploader and configuration UI
  - `run_pipeline(session, file_path, model_selected, total_prompts, config)`: calls the API to summarize and generate prompts
- `doc2image/ui/app/pages/2_Images_history.py`
  - `render_history(session)`: tabular history with selection and detail rendering

Note: The app uses Hydra configs (see `configs/config`) to drive defaults for prompts and LLM parameters when running the UI.

---

## Troubleshooting
- OpenAI: ensure `OPENAI_API_KEY` is valid and the `model_name` exists for your account.
- Ollama: ensure the server is reachable (`OLLAMA_BASE_URL` if not default) and the model name exists in the Ollama library.
- Database: verify `DATABASE_URL` is set before importing/using `doc2image.database`.