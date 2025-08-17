import streamlit as st
import nltk
import language_tool_python
from nltk.corpus import wordnet
from nltk.tokenize import sent_tokenize, word_tokenize
from sentence_transformers import SentenceTransformer
import random
import re

st.set_page_config(page_title="AI Text Humanizer", page_icon="🤖", layout="wide")

# ---------------- AI Humanizer Class ---------------- #
def _download_nltk_data():
    """Downloads required NLTK data packages if they are not already present"""
    #A list of packages the application needs
    required_packages=[
        ('tokenizers/punkt','punkt'),
        ('taggers/averaged_perceptron_tagger','averaged_perceptron_tagger'),
        ('copra/wordnet','wordnet')

    ]

    print("Checking for NLTK data....")
    for path,pkg_id in required_packages:
        try:
            nltk.data.find(path)
            print(f"{pkg_id} is already available")
        except LookupError:
            print(f"Downloading'{pkg_id}'...")
            nltk.download(pkg_id)
            nltk.download('averaged_perceptron_tagger_eng')
            nltk.download('punkt_tab')
            print(f"Finished downloading {pkg_id}",)


def _get_synonyms(word, pos_tag):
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
    synonyms = {lemma.name().replace('_', ' ') for syn in synsets for lemma in syn.lemmas()
                if lemma.name().lower() != word.lower()}
    return list(synonyms)


class AIHumanizer:
    STOP_WORDS = { 'i','me','my','mine','myself','we','us','our','ours','ourselves','you','your','yours','yourself','yourselves','he','him','his','himself','she','her','hers','herself','it','its','itself','they','them','their','theirs','themselves','what','which','who','whom','this','that','these','those','am','is','are','was','were','be','been','being','a','an','the','and','but','if','or','because','as','until','while','of','at','by','for','with','about','against','between','into','through','during','before','after','above','below','to','from','up','down','in','out','on','off','over','under','again','further','then','once','have','has','had','having','do','does','did','doing','will','would','shall','should','can','could','may','might','must','so','than','too','very','s','t','just','don','now'}

    def __init__(self, model_name='paraphrase-MiniLM-L6-v2'):
        _download_nltk_data()
        self.model = SentenceTransformer(model_name)
        self.grammar_tool = language_tool_python.LanguageTool('en-US')

    st.markdown("""
    <style>
        .container {
            background-color: #f9fafb;
            border-radius: 1rem;
            padding: 1.5rem;
            box-shadow: 0 4px 14px rgba(0,0,0,0.08);
            margin-bottom: 2rem;
        }
        .title {
            font-size: 1.875rem;
            font-weight: 700;
            color: #111827;
            margin-bottom: 1rem;
        }
        .subtitle {
            font-size: 1.25rem;
            font-weight: 600;
            color: #374151;
            margin-bottom: 0.5rem;
        }
        textarea {
            border: 2px solid #e5e7eb;
            border-radius: 0.75rem;
            padding: 0.75rem;
            font-size: 1rem;
            width: 100% !important;
            background-color: #ffffff;
        }
        textarea:focus {
            border-color: #3b82f6;
            outline: none;
            box-shadow: 0 0 0 3px rgba(59,130,246,0.3);
        }
    </style>
    """, unsafe_allow_html=True)

    def synonym_replacement(self, text, replacement_prob=0.3):
        words = word_tokenize(text)
        tagged_words = nltk.pos_tag(words)
        new_words = []
        for word, tag in tagged_words:
            if word.lower() in self.STOP_WORDS or tag in ['NNP', 'NNPS'] or not word.isalpha():
                new_words.append(word)
                continue
            if random.random() < replacement_prob:
                synonyms = _get_synonyms(word, tag)
                if synonyms:
                    new_words.append(random.choice(synonyms))
                    continue
            new_words.append(word)
        return ' '.join(new_words)

    def fix_grammar(self, text):
        matches = self.grammar_tool.check(text)
        return language_tool_python.utils.correct(text, matches)

    def humanize(self, text, replacement_prob=0.3, shuffle_sentences=True):
        sentences = sent_tokenize(text)
        processed_sentences = [self.synonym_replacement(s, replacement_prob) for s in sentences]
        if shuffle_sentences and len(processed_sentences) > 2:
            random.shuffle(processed_sentences)
        humanized_text = ' '.join(processed_sentences)
        humanized_text = re.sub(r'\s+([?.!,;:])', r'\1', humanized_text)
        humanized_text = re.sub(r"\s+'s", r"'s", humanized_text)
        return self.fix_grammar(humanized_text)

@st.cache_resource
def load_humanizer():
    return AIHumanizer()

# ---------------- UI Setup ---------------- #

# Inject Tailwind
st.markdown("""
    <script src="https://cdn.tailwindcss.com"></script>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="text-center py-6">
    <h1 class="text-5xl font-bold text-gray-800">🤖 AI Text Humanizer</h1>
    <p class="text-lg text-gray-600 mt-2">Transform AI-generated text into natural, grammatically correct, and human-like writing.</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("""
<div class="p-4 bg-gray-100 rounded-lg shadow">
    <h2 class="text-lg font-semibold">⚙️ Settings</h2>
</div>
""", unsafe_allow_html=True)

replacement_prob = st.sidebar.slider("Synonym Replacement Probability", 0.0, 1.0, 0.4, 0.05)
shuffle_sentences = st.sidebar.checkbox("Shuffle Sentences", value=True)

humanizer = load_humanizer()

# Input box
st.markdown("""
<div class="mb-4">
    <label class="block text-gray-700 font-medium mb-2">✏️ Enter AI-generated text:</label>
</div>
""", unsafe_allow_html=True)


input_text = st.text_area("", height=200, placeholder="Paste AI text here...",label_visibility="collapsed")

if st.button("✨ Humanize Text", help="Make your AI text sound human."):
    if input_text.strip():
        with st.spinner("Transforming text... 🪄"):
            humanized_text = humanizer.humanize(input_text, replacement_prob, shuffle_sentences)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="container"><div class="subtitle">Original Text</div>', unsafe_allow_html=True)
            st.text_area("", value=input_text,height=300, key="original")
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="container"><div class="subtitle">Humanized Text</div>', unsafe_allow_html=True)
            st.text_area("",value=humanized_text, height=300, key="humanized")
            st.markdown('</div>', unsafe_allow_html=True)

        # Button
        st.markdown("""
            <div style="text-align: center; margin-top: 2rem;">
                <button style="background-color: #3b82f6; color: white; font-weight: 600; padding: 0.75rem 2rem; border-radius: 0.75rem; font-size: 1rem; border: none; cursor: pointer;">
                    Compare Texts
                </button>
            </div>
        """, unsafe_allow_html=True)
