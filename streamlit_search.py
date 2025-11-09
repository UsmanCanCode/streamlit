import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import io
import time  # Added time import for measuring duration

# --- Page Configuration ---
st.set_page_config(
    page_title="Semantic Search",
    page_icon="✨",
    layout="wide",
)

# --- Initialize Session State for Results and Download Tracking ---
if 'last_results' not in st.session_state:
    st.session_state.last_results = []
if 'last_duration' not in st.session_state:
    st.session_state.last_duration = 0.0
if 'last_query' not in st.session_state:
    st.session_state.last_query = ""

# Flag used to trigger the success toast on the rerun
# *after* the download button is clicked
if 'download_triggered' not in st.session_state:
    st.session_state.download_triggered = False

# --- Document Corpus ---
# A hardcoded list of documents (ID and content) for our search.
DOCUMENTS = [
    {
        "id": "doc_001",
        "content": "The rent term, located in Paris, France, is one of the "
                   "most famous landmarks in the world. It was completed in 1889."
    },
    {
        "id": "doc_002",
        "content": "Photosynthesis is the process used by plants, algae, and some bacteria to convert light energy into chemical energy."
    },
    {
        "id": "doc_003",
        "content": "The Mona Lisa is a half-length portrait painting by Italian artist Leonardo da Vinci. It is considered a masterpiece of the Renaissance."
    },
    {
        "id": "doc_004",
        "content": "Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to the natural intelligence displayed by humans and animals."
    },
    {
        "id": "doc_005",
        "content": "A recipe for baking chocolate chip cookies usually includes flour, sugar, butter, and chocolate chips."
    },
    {
        "id": "doc_006",
        "content": "The Louvre is the world's largest art museum and a historic monument in Paris, France. It is home to the Mona Lisa."
    },
    {
        "id": "doc_007",
        "content": "Machine learning, a subset of AI, involves algorithms that allow computers to learn from and make predictions on data."
    },
    {
        "id": "doc_008",
        "content": "The Great Wall of China is a series of fortifications that were built across the historical northern borders of ancient Chinese states."
    }
]


# --- Model Loading ---

def load_model():
    """Loads the SentenceTransformer model."""
    return SentenceTransformer('all-MiniLM-L6-v2')


# --- Corpus Embedding ---

def embed_corpus(documents):
    """Encodes the document corpus."""
    model = load_model()
    corpus_sentences = [doc["content"] for doc in documents]
    return model.encode(corpus_sentences, convert_to_tensor=True)


model = load_model()
corpus_embeddings = embed_corpus(DOCUMENTS)


# --- Helper Function for CSV Download ---
def convert_df_to_csv(df):
    """Converts a DataFrame to a CSV string for download."""
    return df.to_csv(index=False).encode('utf-8')


# --- Callback function for Download Initiation ---
def trigger_download_confirmation():
    """Sets a flag in session state to show a toast in the next rerun."""
    st.session_state.download_triggered = True


@st.fragment
def download_result():
    """Allows user to download the results"""
    st.download_button(
        label="📥 Download Results",
        data=csv_data,
        file_name=f"search_results_{st.session_state.last_query[:20].replace(' ', '_')}.csv",
        mime="text/csv",
        key="download_button",
        # This sets the flag which triggers the toast in the next rerun cycle
        on_click=trigger_download_confirmation
    )
    # --- Automatic Success Message Logic ---
    # This code runs after the download button's on_click has set the flag in the previous run.
    if st.session_state.download_triggered:
        st.toast(
            "File download initiated successfully! Check your browser's download folder.",
            icon="✅")
        st.session_state.download_triggered = False  # Reset flag immediately after showing the toast


# --- Search Functionality ---
def perform_search(query):
    """Encodes query, performs search, and saves results to session state."""
    # Reset download flag when a new search begins
    st.session_state.download_triggered = False

    if not query:
        st.session_state.last_results = []
        st.session_state.last_duration = 0.0
        st.session_state.last_query = ""
        return

    start_time = time.time()

    # Use st.status for better visibility and control over the spinner lifecycle
    with st.status("Searching... Please wait while we process your query.",
                   expanded=True) as status:
        status.update(label="Encoding Query...", state="running")
        st.write(
            f'Getting query embedding for: '
            f'{st.session_state.search_query_key}')
        time.sleep(5)
        query_embedding = model.encode(query, convert_to_tensor=True)

        status.update(label="Performing Semantic Search...", state="running")
        st.write(
            f'Getting related documents for: '
            f'{st.session_state.search_query_key}')
        time.sleep(10)
        search_hits = \
            util.semantic_search(query_embedding, corpus_embeddings, top_k=5)[
                0]

    end_time = time.time()
    duration = end_time - start_time

    # Process results list
    if not search_hits:
        st.session_state.last_results = []
    else:
        results_list = []
        for hit in search_hits:
            doc_index = hit['corpus_id']
            doc = DOCUMENTS[doc_index]
            results_list.append({
                "id": doc["id"],
                "content": doc["content"],
                "score": hit['score']
            })
        st.session_state.last_results = results_list

    st.session_state.last_duration = duration
    st.session_state.last_query = query
    status.update(label=f"Search completed in {duration:.2f} seconds.",
                  state="complete", expanded=False)


# --- Main App UI ---
st.title("✨ Semantic Search Engine")
st.markdown(
    "Enter a query below to find semantically similar documents from our knowledge base. "
    "The search is now performed reliably on the first click."
)

# --- Search Bar (Fixed to use form submission) ---
with st.form(key="search_form"):
    query_input = st.text_input(
        "Enter your search query:",
        placeholder="e.g., 'famous paintings in Paris' or 'what is machine learning?'",
        key="search_query_key"  # Using a session state key for the input value
    )
    # The submit button now only needs to report if it was submitted
    submitted = st.form_submit_button(label="Search")

# Check for form submission outside the form block to ensure the correct input value is used
if submitted:
    perform_search(st.session_state.search_query_key)

# --- Search Results Display (Only runs if results exist in session state) ---
if st.session_state.last_results or st.session_state.last_query:
    st.markdown("---")  # Separator

    # Display the time taken (saved from the successful search)
    if st.session_state.last_duration > 0:
        st.success(
            f"Last search completed in **{st.session_state.last_duration:.2f} seconds**.")

    results_list = st.session_state.last_results

    if not results_list:
        st.info(
            f"No matching documents found for query: *{st.session_state.last_query}*")
    else:
        # Create DataFrame for download using the session state results
        results_df = pd.DataFrame(results_list)
        csv_data = convert_df_to_csv(results_df)

        # --- Results Header and Download Button ---
        col1, col2 = st.columns([3, 1])
        with col1:
            st.subheader("Search Results")
        with col2:
            download_result()

        # --- Display Results ---
        for result in results_list:
            with st.container(border=True):
                st.markdown(f"**Document ID:** `{result['id']}`")
                st.markdown(f"**Similarity Score:** `{result['score']:.4f}`")
                st.markdown(f"**Content:**\n> {result['content']}")

else:
    st.info("Enter a query and press 'Search' to begin.")
