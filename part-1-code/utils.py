import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.

def synonym_replacement(example):
    words = example["text"].split()
    # Add a whitelist of simple words to not replace with synonyms
    WHITELIST = set([
        "am","be","been","being","were","were","are","was",
        "a","an","the",
        "and","or",
        "have","has","had","having",
        "do","does","did","doing",
        "can","could","may","might","must","shall","should","will","would",
        "not","no","nor","never","neither","hardly","barely","scarcely",
        "i","you","he","she","it","we","they","me","him","her","us","them",
        "my","mine","your","yours","his","her","hers","its","our","ours","their","theirs",
    ])
    for i, word in enumerate(words):
        if word not in WHITELIST and random.random() < 0.8:
            synonyms = wordnet.synsets(word)
            if synonyms:
                synonym = random.choice(synonyms).lemmas()[0].name()
                words[i] = synonym
    example["text"] = " ".join(words)
    return example

def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation

    # raise NotImplementedError

    ##### YOUR CODE ENDS HERE ######
    example = synonym_replacement(example)

    return example
