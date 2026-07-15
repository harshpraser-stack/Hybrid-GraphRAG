from langchain_chroma import Chroma

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
import pickle
import spacy
load_dotenv()

persistent_directory = "db/chroma_db"

# Load embeddings and vector store
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
llm=OllamaLLM(
    model="mistral"
)

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)
nlp=spacy.load("en_core_web_sm")

# Search for relevant documents
#query = "What was NVIDIA's first graphics accelerator called?"

with open("knowledge_graph.pkl", "rb") as f:
    graph = pickle.load(f)

retriever = db.as_retriever(search_kwargs={"k": 3})

# retriever = db.as_retriever(
#     search_type="similarity_score_threshold",
#     search_kwargs={
#         "k": 5,
#         "score_threshold": 0.3  # Only return chunks with cosine similarity ≥ 0.3
#     }
# )

# Graph lookup function
def get_graph_context(query):
    # words = [
    #     w.strip(",.?").capitalize()
    #     for w in query.split()
    # ]
    #
    # graph_info = []
    #
    # for word in words:
    #
    #     if word in graph:
    #         neighbors = list(graph.neighbors(word))[:5]
    #
    #         graph_info.append(
    #             f"{word} is related to {neighbors}"
    #         )
    #
    # return "\n".join(graph_info)
    # Extract named entities


        doc = nlp(query)

        entities = [ent.text for ent in doc.ents]

        graph_info = []

        for entity in entities:

            # Normalize case
            entity_clean = entity.strip().title()

            if entity_clean in graph:
                neighbors = [
                    n for n in graph.neighbors(entity_clean)
                    if len(n) > 3
                       and not n.islower()
                ][:5]

                graph_info.append(
                    f"{entity_clean} is related to {neighbors}"
                )

        return "\n".join(graph_info)

# Main answer function
def generate_answer(query):

    print(f"\nUser Query: {query}")

    # Vector Retrieval
    docs = retriever.invoke(query)

    print("\n--- Vector Context ---")

    for i, doc in enumerate(docs, 1):
        print(f"\nDocument {i}:\n{doc.page_content}")


    vector_context = "\n\n".join(
        [doc.page_content for doc in docs]
    )


    # Graph Retrieval
    graph_context = get_graph_context(query)

    print("\n--- Graph Context ---")
    print(graph_context)


    # Combine contexts
    combined_prompt = f"""
Answer the question using BOTH vector context and graph context.

Vector Context:
{vector_context}

Graph Context:
{graph_context}

Question:
{query}

Answer:
"""


    # Generate response
    response = llm.invoke(combined_prompt)

    print("\n--- Generated Answer ---\n")

    print(response)


# Interactive loop
if __name__ == "__main__":

    print("\nHybrid Graph RAG Ready (type 'exit' to quit)\n")

    while True:

        query = input("Ask a question: ")

        if query.lower() == "exit":
            break

        generate_answer(query)




# Synthetic Questions:

# 1. "What was NVIDIA's first graphics accelerator called?"
# 2. "Which company did NVIDIA acquire to enter the mobile processor market?"
# 3. "What was Microsoft's first hardware product release?"
# 4. "How much did Microsoft pay to acquire GitHub?"
# 5. "In what year did Tesla begin production of the Roadster?"
# 6. "Who succeeded Ze'ev Drori as CEO in October 2008?"
# 7. "What was the name of the autonomous spaceport drone ship that achieved the first successful sea landing?"
# 8. "What was the original name of Microsoft before it became Microsoft?"