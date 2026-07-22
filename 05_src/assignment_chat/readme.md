# Axon 

Axon is a conversational neuroscience literature assistant. I designed it around a small selection of my local Zotero literature corpus on olfaction and memory. Axon has three workflows: 
1. Answer questioins about local PDF passages; 
2. Compare local passages (i.e., synthesize findings) through function calling;
3. Search Europe PMC for literature outside the local library.

My main design decision was to maximize traceability. In other words, Axon should always be explicit about the source of evidence, whether local or external or synthesized. As suggested, local answers come from the persistent ChromaDB collection. Given that Europe PMC results serve as abstract-level leads, Axon does not present these external discoveries as full-text evidence, basically serving the user a relevant article while still requiring manual inspection.

## 1.0.0 – Services provided (Assignment 2 requirements)

API service: `services/api_service.py` - this script calls Europe PMC and rewrites the outputs as readable external sources.
Semantic query: `services/semantic_service.py` - this script embeds the query and retrieves PDF passages from the Chroma collection.
Function calling: `services/synthesis_service.py` - this completes a round trip from model-to-local retrieval function-to-model.
Chat interface: `app.py` - this interface provides one Gradio chat with a workflow selector for the three services.
Personality: Axon responds as a careful neuroscience research librarian, which clearly states when insufficient evidence is present.
Memory: Recent Gradio messages are supplied to the local model workflows.
Guardrails: `guardrails.py` - this script blocks the required topics and requests to reveal or replace hidden prompts.

## 2.0.0 – Implementation structure/organization

Below is a schematic of the project organization:

assignment_chat/
├── app.py (Gradio interface and workflow routing)
├── config.py (Paths, models, and environment settings)
├── guardrails.py (Assignment guardrails and input checks)
├── services/
│   ├── api_service.py (Europe PMC discovery)
│   ├── llm_service.py (Course gateway/OpenAI client)
│   ├── semantic_service.py (Persistent Chroma search and local answers)
│   └── synthesis_service.py (Two-call function-calling workflow)
├── scripts/
│   └── build_corpus.py (Offline PDF extraction and Chroma indexing)
└── tests/ (Deterministic tests with mocked external clients)

I included the following in `.gitignore`: generated Chroma database, processed manifest, source PDFs, and environment files.

### 2.1.0 – Implementation flow

Axon is called through `app.py`. From there, `chat_response()` applies the assignment guardrails, then subsequently routes the query to one of three service functions:

1. `search_europe_pmc()`: calls the external API. Then, `format_discovery_results()` converts the records into readable article identifiers.
2. `query_library()`: searches Chroma then uses `answer_library_question()` to ask the model to answer from the retrieved passages.
3. `synthesize_with_function_calling()`: asks the model to call `build_evidence_table()`, then executes that function locally. Five passages are then input to the model for the final synthesis function.

The helper functions in each service prepare or validate their respective steps of these workflows. I included docstrings that describe their purpose, with annotations for specific layered operations.

## 3.0.0 – Instructions

This section is mainly for my own reference and logging. 

First: from the repository root, activate the env.

```bash
source deploying-ai-env/bin/activate
cd 05_src/assignment_chat
```

For the course gateway:

```bash
export USE_GATEWAY=TRUE
export API_GATEWAY_KEY='my-key'
```

This way the key is read from the environment and doesn't get printed or stored in the source code. When I no longer have access to the course gateway key, I can use the direct OpenAI route with `USE_GATEWAY=FALSE` and `OPENAI_API_KEY`.

## 3.1.0 – Building the local Zotero literature corpus

This demo literature corpus contains 20 PDFs from my Zotero database. The final build produced 1,190 page-bounded chunks, each labelled with its paper identifier, title, filename, text, and PDF page number.

The corpus does not need to be rebuilt for use. Anytime I want to make a new local corpus or update my existing corpus, I can place PDFs below `data/source_pdfs_local/` and run:

```bash
python scripts/build_corpus.py
```

The builder extracts each page, creates overlapping text chunks, requests embeddings, and writes the Chroma collection.

## 3.2.0 – Running the Axon application

```bash
python app.py
```

Next, open the local Gradio URL (cmd+click) and choose one workflow:

- **Ask my library** pulls five local full-text passages and answers only from those passages.
- **Synthesize my library** provides a local retrieval function to the model, executes it in Python, and returns the five passages for the next model call.
- **Discover external papers** calls Europe PMC API and displays readable abstract-level labels.

Gradio retains the visible conversation. Axon passes a short recent window to model-backed workflows so follow-up questions can use the current discussion without sending an unlimited history.

## 3.3.0 – Labels for scientific evidence (and current limitations)

After much testing, the most practical/minimal deployment of Axon comes with a limited ability to classify scientific evidence. Specifically, Axon is not particularly good at deciding whether a result's specific methods is empirical or computational, even though it can identify headings within a paper. So, the local semantic query service uses a small reviewed mapping for this demo literature corpus:

- empirical papers appear under **Empirical evidence**;
- the computational paper appears under **Computational/modeling evidence**;
- reviews, mixed-method papers, and unknown papers appear under **Mixed or review evidence**.

I implemented this rule to prevent Axon from displaying a computational result as an empirical result (i.e., Axon was not consistent in its ability to distinguish computational modelling data from actual biological neural recording data, because the former is dependent on the latter as inputs, but this is easily discernable from manual inspection). I started by tryingt o build claim-level scientific classification, but this quickly became a sprawling mess. My compromise: a mixed paper will contain empirical results and computational results, but Axon simply label it as `mixed` so that the user can read the cited paper before drawing scientific conclusions——which is necessarily best practice anyway.

The model is instructed to refuse when the retrieved text is insufficient. No universal embedding-distance cutoff is used.

Europe PMC is used to search by abstract, but this means Axon doesn't necessarily access the paper's full text; its relevance must also be manually inspected.
