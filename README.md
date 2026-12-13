\# Enterprise RAG Assistant



An AI-powered document question-answering application

built using Retrieval-Augmented Generation (RAG).



The application allows users to upload PDF documents,

generate embeddings, store them in a persistent FAISS

vector database and ask natural-language questions.



\## Features



\- Multiple PDF document uploads

\- PDF text extraction

\- Sentence-aware text chunking

\- Semantic search

\- Persistent FAISS vector storage

\- Local LLM inference using Ollama

\- Document-grounded question answering

\- Source references and page numbers

\- Document deletion

\- Duplicate document detection

\- Interactive Streamlit interface

\- FastAPI REST API

\- Automated testing

\- Vector index rebuilding



\## Technology Stack



| Component | Technology |

|---|---|

| Language | Python |

| Frontend | Streamlit |

| Backend | FastAPI |

| PDF Processing | PyPDF |

| Embeddings | all-MiniLM-L6-v2 |

| Vector Database | FAISS |

| LLM | Llama 3.2 3B |

| Inference Engine | Ollama |

| Testing | unittest |



\## Architecture



PDF Documents

&#x20;   |

&#x20;   v

Document Loader

&#x20;   |

&#x20;   v

Sentence-aware Chunking

&#x20;   |

&#x20;   v

Sentence Transformers

&#x20;   |

&#x20;   v

FAISS Vector Database

&#x20;   |

&#x20;   v

Semantic Retrieval

&#x20;   |

&#x20;   v

Context Construction

&#x20;   |

&#x20;   v

Ollama LLM

&#x20;   |

&#x20;   v

Answer and Source References



\## Project Structure



```text

enterprise-rag-assistant/

├── app/

│   ├── \_\_init\_\_.py

│   ├── document\_loader.py

│   ├── chunking.py

│   ├── embeddings.py

│   ├── vector\_store.py

│   ├── retriever.py

│   ├── llm.py

│   ├── rag\_pipeline.py

│   ├── main.py

│   └── frontend.py

├── data/

│   ├── documents/

│   └── vector\_store/

├── tests/

├── rebuild\_index.py

├── requirements.txt

├── .env.example

├── .gitignore

└── README.md

```



\## Installation



Install Python and Ollama.



Create a virtual environment:



```powershell

python -m venv venv

```



Activate the virtual environment:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



Install dependencies:



```powershell

python -m pip install -r requirements.txt

```



Download the LLM:



```powershell

ollama pull llama3.2:3b

```



Create the environment configuration:



```powershell

Copy-Item .env.example .env

```



\## Running the Application



Ensure Ollama is running.



Start the backend:



```powershell

python -m uvicorn app.main:app --host=127.0.0.1 --port=8080

```



Open another terminal and activate the virtual environment.



Start the frontend:



```powershell

python -m streamlit run app/frontend.py

```



Open the Streamlit application at localhost:8501.



FastAPI documentation is available at localhost:8080/docs.



\## API Endpoints



| Method | Endpoint | Description |

|---|---|---|

| GET | / | API information |

| GET | /health | Backend health |

| GET | /documents | List indexed documents |

| GET | /stats | Knowledge base statistics |

| POST | /upload | Upload PDF |

| POST | /ask | Ask a question |

| DELETE | /documents/{filename} | Delete document |



\## Rebuilding the Vector Index



Stop the application before rebuilding.



```powershell

python rebuild\_index.py

```



This regenerates embeddings using the current chunking

configuration and backs up the previous vector index.



\## Testing



Place a sample employee\_policy.pdf inside data/documents

to enable the document-based tests.



```powershell

python -m unittest tests.test\_rag\_pipeline -v

```



\## Limitations



\- Supports text-based PDFs.

\- Scanned documents require OCR, which is not implemented.

\- Retrieval quality depends on the document content.

\- Generated answers may occasionally be inaccurate.

\- Designed for local, single-instance usage.

\- Chat history is displayed in the UI but is not used

&#x20; as conversational context by the LLM.

\- Authentication is not implemented.



\## Acknowledgements



This project was inspired by the Enterprise RAG Assistant

repository by YASWANTHI-DEV and implemented independently

for learning and demonstration purposes.

