# Medica

A final-year project that uses retrieval-augmented generation to answer questions from a collection of medical PDFs. The Streamlit app supports typed questions, microphone input, and optional spoken replies. It is a research prototype for exploring document retrieval and should not be used for clinical decisions.

## Run locally

Use Python 3.11 or newer and a virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
```

Copy [.env.example](.env.example) to `.env` and supply your own `OPENAI_API_KEY` and `PINECONE_API_KEY`. Keep the keys in the local file.

Put PDFs you have permission to process in `Medical-Data/`. The repository does not include a source collection. Run the indexing script once for your collection, then start the app.

```sh
python embaddings.py
python -m streamlit run main.py
```

## How retrieval works

[embaddings.py](embaddings.py) reads the PDF pages, splits their text into overlapping chunks, and embeds the chunks using OpenAI. It writes them to a Pinecone index named `medical-data` with the source filename and page metadata.

[main.py](main.py) uses LangChain to retrieve relevant passages for medical questions and streams a response from OpenAI. Its source panel lists passages retrieved for the question. The panel can help you find the original material, but it does not verify individual statements in the generated answer.

OpenAI and Pinecone are external services. Use public or appropriately licensed documents and avoid entering personal or patient information.
