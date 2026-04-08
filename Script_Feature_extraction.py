import pandas as pd
import numpy as np
import re
import string
import glob
import librosa
import pydub
import os

import jiwer

from deepmultilingualpunctuation import PunctuationModel
import stanza
# manual downoad: https://huggingface.co/stanfordnlp/stanza-en/tree/main/models
from transformers import AutoModelForSequenceClassification, AutoTokenizer, AutoConfig
from scipy.special import softmax



text = pd.read_csv('APGS_text_data_TEST_Online_Aug2024_Dec2025.csv')
print(text.shape)
print(text['SubjectID'].nunique())
print(text[text['Task'] == 'READ']['SubjectID'].nunique())
print(text[text['Task'] == 'PICT']['SubjectID'].nunique())
print(text[text['Task'] == 'MONO']['SubjectID'].nunique())

read = text.loc[text['Task'] == 'READ']
print('\n=== read ===', read.shape)
print(read['Text_dur'].describe())

print('0 sec duration:', read.loc[(read['Text_dur'] == 0)].shape)

for duration in [10, 20, 30, 40]:
    print('<', duration, 'sec duration:', read.loc[(read['Text_dur'] < duration)].shape)

read.loc[:, 'Text_cln']  = read.loc[:,'Text'].str.lower()

read.loc[:, 'Text_cln']  = read['Text_cln'].str.replace(f'[{string.punctuation}]', '', regex=True)

for i in range(10):
    print(read.loc[(read['Text_dur'] >20), 'Text_cln'].iloc[i], '\n')

read.loc[:, 'Text_cln'] = read['Text_cln'].apply(lambda x: re.sub(r'northwind', r'north wind', str(x)))
read.loc[:, 'Text_cln'] = read['Text_cln'].apply(lambda x: re.sub(r'traveler', r'traveller', str(x)))

# Clean everything in the front
read.loc[:, 'Text_cln']  = read['Text_cln'].apply(
    lambda x: re.sub(r'^.*?(the north wind and the sun)', r'\1', x)  #\1: captured group -the north wind and the sun'
    if isinstance(x, str) and 'the north wind and the sun' in x
    else x
)

# Clean everything at the end
read.loc[:, 'Text_cln'] = read['Text_cln'].apply(
    lambda x: re.sub(r'(stronger of the two|stronger of two).*$' , r'\1', x)  # \1: captured group
    if isinstance(x, str) and re.search(r'(stronger of the two|stronger of two)', x)
    else x
)

# Clean everything at the end
pattern = r"\b(?:thank you for watching|thank you|you|okay|yeah|stop|hmm|un|um|no|yes|well|thats it|thatll do|youtube|youtube click start|click|start)(?:\s+(?:thank you for watching|thank you|you|okay|yeah|stop|hmm|un|um|no|yes|well|thats it|thatll do|youtube|youtube click start|click|start))*\b$"

read.loc[:, 'Text_cln'] = read['Text_cln'].str.replace(pattern, '', regex=True) 

#Collapse single words repeated >3 times
read.loc[:, 'Text_cln'] = read['Text_cln'].apply(lambda x: re.sub(r'\b(\w+)( \1){3,}\b', r'\1', str(x)))

#collapses sequences of 1–20 words repeated 3+ times
read.loc[:, 'Text_cln'] = read['Text_cln'].apply(lambda x: re.sub(r'(\b(\w+\s+){1,20})\1\1+', r'\1', str(x)))

reference = 'The North Wind and the Sun were disputing which was the stronger, when a traveller came along wrapped in a warm cloak. They agreed that the one who first succeeded in making the traveller take his cloak off should be considered stronger than the other. Then the North Wind blew as hard as he could, but the more he blew the more closely did the traveller fold his cloak around him, and at last the North Wind gave up the attempt. Then the Sun shone out warmly, and immediately the traveller took off his cloak. And so the North Wind was obliged to confess that the Sun was the stronger of the two.'
print(len(reference.split()))

reference = re.sub(f'[{string.punctuation}]', '', reference).lower()
print(len(reference.split()))
print(reference)

# Calculate word N
read.loc[:, 'word_n'] = read['Text_cln'].apply(lambda x: len(str(x).split()))

print(read['word_n'].describe())
print(read.loc[(read['Text_dur'] >20), 'word_n'].describe())

# Calculate WER
read.loc[:, 'wer'] = read.apply(lambda row: jiwer.wer(reference, row['Text_cln']) if row['word_n'] > 1 else float('nan'), axis=1)
print(read['wer'].describe())

print("wer>0.5", read.loc[read['wer']>0.5].shape)
for txt in read.loc[read['wer'] > 0.5, 'Text_cln']:
    print(txt, '\n')
print("wer>0.6", read.loc[read['wer']>0.6].shape)
print("wer>0.8", read.loc[read['wer']>0.8].shape)
print("'Text_dur'> 20 & wer>0.5", read.loc[(read['Text_dur']> 20) & (read['wer'] > 0.5)].shape)

print(read.shape)
print(read.columns)
read.to_csv('APGS_read_Dec2025.csv', index=False)




mono_pic = text.loc[(text['Task'] == 'MONO') | (text['Task'] == 'PICT')]
print(text.loc[(text['Task'] == 'MONO') | (text['Task'] == 'PICT')].shape)
print('\n=== mono_pic ===', mono_pic.shape)

print('For MONO task:')
print(mono_pic.loc[mono_pic['Task'] == 'MONO', 'Text_dur'].describe())

duration_ranges = [(0, 20), (20, 30), (30, 40)]  

for lower, upper in duration_ranges:

    filtered_data = mono_pic.loc[(mono_pic['Task'] == 'MONO') & (mono_pic['Text_dur'] >= lower) & (mono_pic['Text_dur'] < upper)]
    
    print(f'Duration between {lower} and {upper} sec:', filtered_data.shape)
        
    for txt in filtered_data['Text']:
        print(txt, '\n')

print('For PICT task:')
print(mono_pic.loc[mono_pic['Task'] == 'PICT', 'Text_dur'].describe())

duration_ranges = [(0, 20), (20, 30), (30, 40)] 

for lower, upper in duration_ranges:

    filtered_data = mono_pic.loc[(mono_pic['Task'] == 'PICT') & (mono_pic['Text_dur'] >= lower) & (mono_pic['Text_dur'] < upper)]
    
    print(f'Duration between {lower} and {upper} sec:', filtered_data.shape)
    
    for txt in filtered_data['Text']:
        print(txt, '\n')

mono_pic.loc[:, 'Text_cln'] = mono_pic.loc[:,'Text'].str.lower()

pattern = r"\b(?:thanks for watching|thank you for watching|thank you|you|okay|yeah|stop|start|finish|hmm|un|um|no|yes)(?:\W*(?:thanks for watching|thank you for watching|thank you|you|okay|yeah|stop|start|finish|hmm|un|um|no|yes))*\W*$"

mono_pic.loc[:, 'Text_cln'] = mono_pic['Text_cln'].str.replace(pattern, '', regex=True)

# Collapse any repeated punctuation (e.g., !!!, ???, ..., ,, ;;) to a single character

mono_pic.loc[:, 'Text_cln'] = mono_pic['Text_cln'].apply(lambda x: re.sub(r'([^\w\s])\s*\1+', r'\1', str(x)))
# ([^\w\s]) → captures any character that is NOT a word character or whitespace

#Collapse single words repeated >3 times
mono_pic.loc[:, 'Text_cln'] = mono_pic['Text_cln'].apply(lambda x: re.sub(r'\b(\w+)( \1){3,}\b', r'\1', str(x)))

#collapses sequences of 1–20 words repeated 3+ times
mono_pic.loc[:, 'Text_cln'] = mono_pic['Text_cln'].apply(lambda x: re.sub(r'(\b(\w+\s+){1,20})\1\1+', r'\1', str(x)))

mono_pic.loc[:, 'Text_cln'] = mono_pic['Text_cln'].apply(lambda x: re.sub(r'((?:[a-zA-Z\']+\W+){1,30})\1\1+', r'\1', str(x)))

#### Remove punctuations 
mono_pic.loc[:, 'Text_cln'] = mono_pic['Text_cln'].str.replace(r'[.,?!;:]', '', regex=True)

model = PunctuationModel(model="/working/lab_miguelr/fangyuC/PhD_project/APGS_Speech/Transcription/deepmultilingualpunctuation")

mono_pic.loc[:, 'Text_cln'] = mono_pic['Text_cln'].apply(
    lambda x: model.restore_punctuation(x) if isinstance(x, str) and x.strip() else "")

mono_pic.loc[:, 'Text_cln'] = mono_pic['Text_cln'].apply(
    lambda x: re.sub(r'\. and', ', and', x) if isinstance(x, str) else x
)

# Calculate word N
mono_pic.loc[:, 'word_n'] = mono_pic['Text_cln'].apply(
    lambda x: len(re.findall(r'\b\w+\b', str(x)))
) 
print(mono_pic['word_n'].describe())

print('For MONO task:')
print(mono_pic.loc[mono_pic['Task'] == 'MONO', 'word_n'].describe())

for length in [20, 30, 40, 50, 60, 70]:
    print('<', length, 'words:', mono_pic.loc[(mono_pic['Task'] == 'MONO') & (mono_pic['word_n'] < length)].shape)

length_ranges = [(30, 40), (40, 50), (50, 60), (60, 70)] 

for lower, upper in length_ranges:

    filtered_data = mono_pic.loc[(mono_pic['Task'] == 'MONO') & (mono_pic['word_n'] >= lower) & (mono_pic['word_n'] < upper)]
    
    print(f'Word length between {lower} and {upper}:', filtered_data.shape)
    
    for txt in filtered_data['Text_cln']:
        print(txt, '\n')

length_ranges = [(400, 500), (500, 600)] 

for lower, upper in length_ranges:

    filtered_data = mono_pic.loc[(mono_pic['Task'] == 'MONO') & (mono_pic['word_n'] >= lower) & (mono_pic['word_n'] < upper)]
    
    print(f'Word length between {lower} and {upper}:', filtered_data.shape)
    
    for txt in filtered_data['Text_cln']:
        print(txt, '\n')

print('For PICT task:')
print(mono_pic.loc[mono_pic['Task'] == 'PICT', 'word_n'].describe())

for length in [20, 30, 40, 50, 60, 70]:
    print('<', length, 'words:', mono_pic.loc[(mono_pic['Task'] == 'PICT') & (mono_pic['word_n'] < length)].shape)

length_ranges = [(40, 50), (50, 60), (60, 70)] 

for lower, upper in length_ranges:

    filtered_data = mono_pic.loc[(mono_pic['Task'] == 'PICT') & (mono_pic['word_n'] >= lower) & (mono_pic['word_n'] < upper)]
    
    print(f'Word length between {lower} and {upper}:', filtered_data.shape)
    
    for txt in filtered_data['Text_cln']:
        print(txt, '\n')


length_ranges = [(500, 600), (600, 700)] 

for lower, upper in length_ranges:

    filtered_data = mono_pic.loc[(mono_pic['Task'] == 'PICT') & (mono_pic['word_n'] >= lower) & (mono_pic['word_n'] < upper)]
    
    print(f'Word length between {lower} and {upper}:', filtered_data.shape)
    
    for txt in filtered_data['Text_cln']:
        print(txt, '\n')

print(mono_pic.shape)
print(mono_pic.columns)


# Initialize the pipeline
nlp = stanza.Pipeline(lang='en', processors='tokenize,pos,lemma,depparse,mwt', 
                      dir='/working/lab_miguelr/fangyuC/PhD_project/APGS_Speech/Transcription/stanza_resources', download_method=None)

syntax_cols = [
    # sentence metrics
    "n_sentences", "avg_sent_len",
    # clause metrics
    "clauses", "subor_clauses", "subor_clauses_p",
    # phrase / lexical metrics
    "con_density", "vocab", "vocab_p", "mlt", "n_tunits"
]
print(syntax_cols)

def syntax_stanza(text):
    if not isinstance(text, str) or text.strip() == "":
        return pd.Series({col: np.nan for col in syntax_cols})

    doc = nlp(text)
    
    # Clause settings
    total_clauses = 0
    subordinate_clauses = 0
    total_words = []
    content_words = []
    t_units = []

    main_clause_deprels = {'root', 'conj', 'parataxis'}
    subclause_deprels = {'advcl', 'ccomp', 'xcomp', 'acl', 'acl:relcl'}
    min_clause_len = 2 # Only clauses with 2 or more words are counted.

    # Phrase / lexical settings
    content_tags = {'NOUN', 'VERB', 'ADJ', 'ADV'}

    # ---------- Main loop ----------
    for sentence in doc.sentences:
        words = [w for w in sentence.words if w.upos != 'PUNCT']
        total_words.extend(w.text for w in words)
        content_words.extend(w for w in words if w.upos in content_tags)

        # Clause counting
        for word in words:
            if word.deprel in main_clause_deprels.union(subclause_deprels):
                clause_tokens = [w for w in sentence.words if w.id == word.id or w.head == word.id]
                valid_tokens = [w for w in clause_tokens if w.upos != 'PUNCT']
                if len(valid_tokens) >= min_clause_len:
                    total_clauses += 1
                    if word.deprel in subclause_deprels:
                        subordinate_clauses += 1

        # T-units
        for word in words:
            if word.deprel == 'root' and word.upos in {'VERB', 'AUX'}:
                t_units.append(word.id)
            elif word.deprel in {'parataxis', 'conj'}:
                head = next((w for w in words if w.id == word.head), None)
                if head and head.upos in {'VERB', 'AUX'}:
                    if any(w.head == word.id and w.feats and 'Tense' in w.feats for w in words):
                        t_units.append(word.id)

    # ---------- Final calculations ----------
    num_t_units = len(set(t_units))
    total_word_count = len(total_words)
    unique_count = len(set(total_words))
    n_sentences = len(doc.sentences)
    avg_sent_len = total_word_count / n_sentences if n_sentences else 0
    content_density = len(content_words) / total_word_count if total_word_count else 0
    unique_p = unique_count / total_word_count if total_word_count else 0
    percent_subordinate = subordinate_clauses / total_clauses if total_clauses else 0

    return pd.Series({
        # sentence metrics
        "n_sentences": n_sentences,
        "avg_sent_len": round(avg_sent_len, 2),
        # clause metrics
        'clauses': total_clauses,
        'subor_clauses': subordinate_clauses,
        'subor_clauses_p': round(percent_subordinate, 2),
        # phrase / lexical metrics
        "con_density": round(content_density, 2),
        "vocab": unique_count,
        "vocab_p": round(unique_p, 2),
        "mlt": round(total_word_count / num_t_units, 2) if num_t_units else 0,
        "n_tunits": num_t_units
    })

def extract_syntax_features(text):
    if isinstance(text, str) and text.strip():
        r = syntax_stanza(text)
        return pd.Series({c: r[c] for c in syntax_cols})
    return pd.Series({c: np.nan for c in syntax_cols})

mono_pic.loc[:, syntax_cols] = mono_pic["Text_cln"].apply(extract_syntax_features)
print(mono_pic[syntax_cols].describe())
print(mono_pic[syntax_cols].isna().mean().sort_values(ascending=False))
print(mono_pic.shape)
print(mono_pic.columns)


pos_cols = [
    # counts
    'NOUN_count', 'PRON_count', 'NOUN_PRON_count',
    'VERB_count', 'AUX_count', 'VERB_AUX_count',
    'ADJ_count', 'ADV_count', 'ADJ_ADV_count',
    'INTJ_count', 'NUM_count',
    'noun_mods_count', 'verb_mods_count',
    'noun_mods_per_sent', 'verb_mods_per_sent',
    # ratios
    'NOUN_ratio', 'PRON_ratio', 'NOUN_PRON_ratio', 'NOUN_to_PRON_ratio',
    'VERB_ratio', 'AUX_ratio', 'VERB_AUX_ratio', 'VERB_to_AUX_ratio',
    'ADJ_ratio', 'ADV_ratio', 'ADJ_ADV_ratio',
    'INTJ_ratio', 'NUM_ratio',
    'noun_mods_ratio', 'verb_mods_ratio'
]
print(pos_cols)

def pos_stanza(text):
    if not isinstance(text, str) or text.strip() == "":
        return pd.Series({col: np.nan for col in pos_cols})

    doc = nlp(text)
    total_words = 0
    n_sentences = len(doc.sentences) if doc.sentences else 1

    # POS counts
    pos_counts = dict.fromkeys(['NOUN','PRON','VERB','AUX','ADJ','ADV','INTJ','NUM'], 0)
    noun_mods = 0
    verb_mods = 0

    # Loop through sentences
    for sentence in doc.sentences:
        words = [w for w in sentence.words if w.upos != 'PUNCT']
        total_words += len(words)

        for word in words:
            if word.upos in pos_counts:
                pos_counts[word.upos] += 1

            # modifiers
            head = next((w for w in sentence.words if w.id == word.head), None)
            if head:
                if word.deprel in {'amod','compound','nummod','poss','det','appos','acl','relcl','prep'} and head.upos == 'NOUN':
                    noun_mods += 1
                elif word.deprel in {'advmod','aux','neg','prt','prep','advcl','xcomp','ccomp'} and head.upos == 'VERB':
                    verb_mods += 1

    def safe_div(n, d): return n / d if d else np.nan

    return pd.Series({
        # counts
        'NOUN_count': pos_counts['NOUN'],
        'PRON_count': pos_counts['PRON'],
        'NOUN_PRON_count': pos_counts['NOUN'] + pos_counts['PRON'],

        'VERB_count': pos_counts['VERB'],
        'AUX_count': pos_counts['AUX'],
        'VERB_AUX_count': pos_counts['VERB'] + pos_counts['AUX'],

        'ADJ_count': pos_counts['ADJ'],
        'ADV_count': pos_counts['ADV'],
        'ADJ_ADV_count': pos_counts['ADJ'] + pos_counts['ADV'],

        'INTJ_count': pos_counts['INTJ'],
        'NUM_count': pos_counts['NUM'],

        'noun_mods_count': noun_mods,
        'verb_mods_count': verb_mods,
        'noun_mods_per_sent': round(safe_div(noun_mods, n_sentences), 2),
        'verb_mods_per_sent': round(safe_div(verb_mods, n_sentences), 2),

        # ratios
        'NOUN_ratio': safe_div(pos_counts['NOUN'], total_words),
        'PRON_ratio': safe_div(pos_counts['PRON'], total_words),
        'NOUN_PRON_ratio': safe_div(pos_counts['NOUN'] + pos_counts['PRON'], total_words),
        'NOUN_to_PRON_ratio': safe_div(pos_counts['NOUN'], pos_counts['PRON']),

        'VERB_ratio': safe_div(pos_counts['VERB'], total_words),
        'AUX_ratio': safe_div(pos_counts['AUX'], total_words),
        'VERB_AUX_ratio': safe_div(pos_counts['VERB'] + pos_counts['AUX'], total_words),
        'VERB_to_AUX_ratio': safe_div(pos_counts['VERB'], pos_counts['AUX']),

        'ADJ_ratio': safe_div(pos_counts['ADJ'], total_words),
        'ADV_ratio': safe_div(pos_counts['ADV'], total_words),
        'ADJ_ADV_ratio': safe_div(pos_counts['ADJ'] + pos_counts['ADV'], total_words),

        'INTJ_ratio': safe_div(pos_counts['INTJ'], total_words),
        'NUM_ratio': safe_div(pos_counts['NUM'], total_words),

        'noun_mods_ratio': safe_div(noun_mods, total_words),
        'verb_mods_ratio': safe_div(verb_mods, total_words)
    })

def extract_pos_features(text):
    if isinstance(text, str) and text.strip():
        r = pos_stanza(text)
        return pd.Series({c: r[c] for c in pos_cols})
    return pd.Series({c: np.nan for c in pos_cols})

mono_pic[pos_cols] = mono_pic['Text_cln'].apply(extract_pos_features)
print(mono_pic[pos_cols].describe())
print(mono_pic[pos_cols].isna().mean().sort_values(ascending=False))

print(mono_pic.shape)
print(mono_pic.columns)


# Sentment analysis
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax

model_name = "/working/lab_miguelr/fangyuC/PhD_project/APGS_Speech/Transcription/cardiffnlp-twitter-roberta-base-sentiment-latest"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.eval()  # inference mode

def analyze_sentiment(txt, max_length=512):
    tokens = tokenizer.encode(txt, add_special_tokens=True)
    chunks = [tokens[i:i + max_length] for i in range(0, len(tokens), max_length)]

    total_scores = np.zeros(model.config.num_labels)

    for chunk in chunks:
        inputs = {
            "input_ids": torch.tensor([chunk]),
            "attention_mask": torch.ones(1, len(chunk), dtype=torch.long)
        }

        with torch.no_grad():
            output = model(**inputs)
            scores = softmax(output.logits[0].numpy())
            total_scores += scores

    avg_scores = total_scores / len(chunks)
    return {model.config.id2label[i]: float(f"{avg_scores[i]:.2f}") for i in range(len(avg_scores))}
    

def extract_sentiment_scores(txt):
    result = analyze_sentiment(txt)
    return pd.Series({
        'neg': result.get('negative', 0.0),
        'neu': result.get('neutral', 0.0),
        'pos': result.get('positive', 0.0),
        'sentiment': max(result, key=result.get)
    })

mono_pic[['neg', 'neu', 'pos', 'sentiment']] = mono_pic['Text_cln'].apply(
    extract_sentiment_scores)

print(mono_pic[['neg', 'pos', 'neu']].describe())
print(mono_pic[['sentiment']].value_counts())
print(mono_pic[['sentiment']].isna().sum())

# mattr 
def mattr(text, window_size=50):
    if not isinstance(text, str) or text.strip() == "":
        return np.nan

    # Remove punctuation and split into tokens
    tokens = re.findall(r'\b\w+\b', text.lower())
    n = len(tokens)
    
    # Use smaller window if text is shorter
    window_size = min(window_size, n)
    
    if n <= window_size:
        # fallback to simple TTR
        return len(set(tokens)) / n if n > 0 else np.nan
    
    ttrs = []
    for i in range(n - window_size + 1):
        window = tokens[i:i + window_size]
        ttrs.append(len(set(window)) / window_size)
    
    return np.mean(ttrs) if ttrs else np.nan

mono_pic.loc[:, 'mattr'] = mono_pic['Text_cln'].apply(mattr)
print(mono_pic['mattr'].describe())

# n_char
def mean_word_length(text):
    if not isinstance(text, str) or text.strip() == "":
        return np.nan
    # Split text into words and remove punctuation
    words = re.findall(r'\b\w+\b', text.lower())
    if len(words) == 0:
        return np.nan
    lengths = [len(word) for word in words]
    return np.mean(lengths)

mono_pic.loc[:, 'n_char'] = mono_pic['Text_cln'].apply(mean_word_length)
print(mono_pic['n_char'].describe())

print(mono_pic.shape)
print(mono_pic.columns)
mono_pic.to_csv('APGS_mono_pic_Dec2025.csv', index=False)


# Combine READ, PICT, MONO
mono_pic = pd.read_csv('APGS_mono_pic_Dec2025.csv')
read = pd.read_csv('APGS_read_Dec2025.csv')

print(mono_pic.shape)
print(read.shape)

print(mono_pic['SubjectID'].nunique())
print(read['SubjectID'].nunique())

text = pd.concat([read, mono_pic], ignore_index=True)
print(text.shape)
print(text.columns)

#speech_rate
text.loc[:, 'speech_rate'] = np.where(
    (text['word_n'] == 0) | (text['Text_dur'] == 0), np.nan,
    round(text['word_n'] / text['Text_dur'], 1)
)

for task in ['READ', 'PICT', 'MONO']:
    print(task)
    print(text[text['Task']==task]['speech_rate'].describe())

# QC
rd_condition = (
    (text['Task'] == 'READ') &
    (text['word_n'] >= 90)
)

mp_condition = (
    ((text['Task'] == 'MONO') | (text['Task'] == 'PICT')) &
    (text['word_n'] >= 40)
)
print('condition & READ', text[rd_condition & (text['Task'] == 'READ')].shape)
print('PICT & condition', text[(text['Task'] == 'PICT') & mp_condition].shape)
print('MONO & condition', text[(text['Task'] == 'MONO') & mp_condition].shape)

print(text[(text['Task'] == 'READ') & rd_condition]['SubjectID'].nunique())
print(text[(text['Task'] == 'PICT') & mp_condition]['SubjectID'].nunique())
print(text[(text['Task'] == 'MONO') & mp_condition]['SubjectID'].nunique())

text.loc[:, 'QC'] = np.where(
    ((text['Task'] == 'READ') & rd_condition) | 
    (((text['Task'] == 'MONO') | (text['Task'] == 'PICT')) & mp_condition), 'yes', 'no'
)
text[(text['QC'] == 'yes')]['SubjectID'].nunique()


print(text.shape)
print(text.columns)
text.to_csv('APGS_text_feature_data_Dec2025.csv', index=False)
