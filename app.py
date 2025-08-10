# AI Text Humanizer with Streamlit UI
# This script uses NLTK for synonym replacement and sentence shuffling
# to make AI-generated text sound more human.

# --- Installation ---
# 1. Make sure you have Python installed.
# 2. Install the required libraries by running this command in your terminal:
#    pip install streamlit nltk torch sentence-transformers

# --- Running the App ---
# 1. Save the code as a Python file (e.g., app.py).
# 2. Run the app from your terminal:
#    streamlit run app.py
#
# 3. The first time you run this script, it will download NLTK data.
#    This happens automatically in the background.

import streamlit as st
import nltk
from nltk.corpus import wordnet
from nltk.tokenize import sent_tokenize, word_tokenize
from sentence_transformers import SentenceTransformer
import random
import re
import language_tool_python



class AIHumanizer:
    """
    A class to "humanize" AI-generated text by replacing words with
    synonyms and rephrasing sentences.
    """
    # A set of common English "stop words" that should not be replaced.
    STOP_WORDS = {
        'i', 'me', 'my', 'mine', 'myself', 'we', 'us', 'our', 'ours', 'ourselves',
        'you', 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself',
        'she', 'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their',
        'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', 'these',
        'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'a', 'an', 'the',
        'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at',
        'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through',
        'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
        'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once',
        'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
        'will', 'would', 'shall', 'should', 'can', 'could', 'may', 'might', 'must',
        'so', 'than', 'too', 'very', 's', 't', 'just', 'don', 'now'
    }

    def __init__(self, model_name='paraphrase-MiniLM-L6-v2'):
        """
        Initializes the Humanizer.
        """
        self._download_nltk_data()
        self.model = SentenceTransformer(model_name)
        self.grammar_tool = language_tool_python.LanguageTool('en-US')  # Grammar checker


    def _download_nltk_data(self):
        """
        Downloads necessary NLTK data if not already present.
        """
        required_data = [
            ('tokenizers/punkt', 'punkt'),
            ('taggers/averaged_perceptron_tagger', 'averaged_perceptron_tagger'),
            ('corpora/wordnet', 'wordnet')
        ]
        for path, pkg_id in required_data:
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(pkg_id)

    def _get_synonyms(self, word, pos_tag):
        """
        Finds synonyms for a word given its part-of-speech tag.
        """
        # Map NLTK POS tags to WordNet POS tags
        if pos_tag.startswith('J'):
            pos = wordnet.ADJ
        elif pos_tag.startswith('V'):
            pos = wordnet.VERB
        elif pos_tag.startswith('N'):
            pos = wordnet.NOUN
        elif pos_tag.startswith('R'):
            pos = wordnet.ADV
        else:
            return []

        synsets = wordnet.synsets(word, pos=pos)
        synonyms = set()
        for syn in synsets:
            for lemma in syn.lemmas():
                # Add synonyms that are different from the original word
                if lemma.name().lower() != word.lower():
                    synonyms.add(lemma.name().replace('_', ' '))
        return list(synonyms)

    def synonym_replacement(self, text, replacement_prob=0.3):
        """
        Replaces some words (adjectives, adverbs, nouns) with their synonyms,
        while avoiding stop words and proper nouns.
        """
        words = word_tokenize(text)
        tagged_words = nltk.pos_tag(words)
        new_words = []

        for word, tag in tagged_words:
            # Skip replacement for stop words, proper nouns ('NNP', 'NNPS'), and punctuation.
            if word.lower() in self.STOP_WORDS or tag in ['NNP', 'NNPS'] or not word.isalpha():
                new_words.append(word)
                continue

            # Proceed with replacement based on probability
            if random.uniform(0, 1) < replacement_prob:
                synonyms = self._get_synonyms(word, tag)
                if synonyms:
                    # Choose a random synonym
                    new_word = random.choice(synonyms)
                    new_words.append(new_word)
                    continue

            # If no replacement, keep the original word
            new_words.append(word)

        # Reconstruct the sentence carefully to handle punctuation
        return ' '.join(new_words)



    def fix_grammar(self, text):
        """Corrects grammar issues in the text."""
        matches = self.grammar_tool.check(text)
        corrected_text = language_tool_python.utils.correct(text, matches)
        return corrected_text

    def humanize(self, text, replacement_prob=0.3, shuffle_sentences=True):
        """
        Applies the full humanization process to the text.
        """
        # 1. Sentence Tokenization
        sentences = sent_tokenize(text)

        # 2. Synonym Replacement within each sentence
        processed_sentences = [self.synonym_replacement(s, replacement_prob=replacement_prob) for s in sentences]

        # 3. (Optional) Shuffle sentences to change text structure
        if shuffle_sentences and len(processed_sentences) > 2:
            random.shuffle(processed_sentences)

        # 4. Join the sentences back together and clean up spacing
        humanized_text = ' '.join(processed_sentences)
        # Regex to fix spacing around punctuation
        humanized_text = re.sub(r'\s+([?.!,;:])', r'\1', humanized_text)
        humanized_text = re.sub(r'\s+\'s', r"'s", humanized_text)

        humanized_text = self.fix_grammar(humanized_text)


        return humanized_text


@st.cache_resource
def load_humanizer():
    """Loads the AIHumanizer instance and caches it for performance."""
    return AIHumanizer()


def main():
    """
    The main function that runs the Streamlit application.
    """
    st.set_page_config(page_title="AI Text Humanizer", page_icon="🤖", layout="wide")

    st.title("🤖 AI Text Humanizer")
    st.write(
        "Make AI-generated text sound more natural. This tool rephrases content by "
        "substituting words with synonyms and shuffling sentence order. "
        "Use the sidebar to fine-tune the results."
    )
    st.markdown("---")

    # --- Sidebar for Settings ---
    st.sidebar.header("⚙️ Humanization Settings")
    replacement_prob = st.sidebar.slider(
        "Synonym Replacement Probability",
        min_value=0.0, max_value=1.0, value=0.4, step=0.05,
        help="The likelihood of a word being replaced with a synonym. Higher values result in more changes."
    )
    shuffle_sentences = st.sidebar.checkbox(
        "Shuffle Sentences",
        value=True,
        help="Randomly re-order sentences to alter the paragraph's structure. Best for longer texts."
    )

    st.sidebar.markdown("---")
    st.sidebar.info(
        "This is a demo application. The 'humanization' is based on simple "
        "natural language processing techniques and does not use a large language model "
        "for generative paraphrasing."
    )

    # --- Load Model ---
    with st.spinner("Warming up the humanizer... This may take a moment on the first run."):
        humanizer = load_humanizer()

    # --- Input and Output Display ---
    input_text = st.text_area(
        "Enter the AI text to humanize:",
        height=250,
        placeholder="The rapid advancement of artificial intelligence presents numerous opportunities for innovation..."
    )

    if st.button("✨ Humanize It!"):
        if input_text.strip():
            with st.spinner("Applying human touch... ✍️"):
                humanized_text = humanizer.humanize(
                    input_text,
                    replacement_prob=replacement_prob,
                    shuffle_sentences=shuffle_sentences
                )

            st.markdown("---")
            st.header("Results")

            # Display results side-by-side for comparison
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original Text")
                st.text_area("", value=input_text, height=300,key="original")
            with col2:
                st.subheader("Humanized Version")
                st.text_area("", value=humanized_text, height=300, key="humanized")
        else:
            st.warning("Please enter some text to humanize.")


if __name__ == "__main__":
    main()