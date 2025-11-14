import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast, AddedToken
import torch

from extract_tokens import load_schema
from extract_airport import extract_airport_tokens

PAD_IDX = 0

_SUFFIX_MAX = 10

SQL_COMMAND_TOKENS = [
    # core keywords
    "SELECT", "FROM", "WHERE", "GROUP", "BY", "HAVING", "ORDER", "LIMIT",
    "OFFSET", "DISTINCT", "ALL", "AS",
    # joins
    "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "OUTER", "ON", "USING",
    # set ops
    "UNION", "INTERSECT", "EXCEPT",
    # subqueries / logic
    "EXISTS", "IN", "ANY", "ALL", "NOT", "AND", "OR", "CASE", "WHEN", "THEN", "ELSE", "END",
    # DDL/DML that sometimes appears in supervision
    "CREATE", "TABLE", "INSERT", "INTO", "VALUES", "UPDATE", "DELETE",
    # functions / misc
    "COUNT", "SUM", "AVG", "MIN", "MAX", "LIKE", "BETWEEN", "IS", "NULL",
    # ordering
    "ASC", "DESC"
]

def _keyword_addedtokens_with_space(keywords):
    """
    Return two sets:
      - with-space: AddedToken(" SELECT", ...)
      - no-space:   AddedToken("SELECT", ...)   (helps at sequence start)
    """
    with_space = [AddedToken(" " + kw, lstrip=False, rstrip=False, single_word=False)
                  for kw in keywords]
    no_space   = [AddedToken(kw,       lstrip=False, rstrip=False, single_word=False)
                  for kw in keywords]
    return with_space, no_space

def _suffix_addedtokens(max_n=_SUFFIX_MAX):
    # Encourage sticking to the left token on encode (airline + _1 -> airline_1)
    return [AddedToken(f"_{i}", lstrip=True, rstrip=False, single_word=False) for i in range(max_n)]

def _dot_addedtoken():
    # Ensure '.' is a stable single token
    return AddedToken(".", lstrip=False, rstrip=False, single_word=False)

def _comma_addedtoken():
    # Ensure ',' is a stable single token
    return AddedToken(" , ", lstrip=False, rstrip=False, single_word=False)

class T5Dataset(Dataset):

    def __init__(self, data_folder, split, add_sql_tokens=True):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        self.dataset = []
        self.tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small")
        self.process_data(data_folder, split)
        print("Before adding new tokens:")
        print(self.compute_stats())

        self.dataset = []
        extra_tokens_strings = []
        extra_tokens_strings.extend(load_schema("data/flight_database.schema"))

        CITY_STRING_TOKENS, AIRLINE_STRING_TOKENS, IDENTIFIER_TOKENS = extract_airport_tokens()
        extra_tokens_strings.extend(CITY_STRING_TOKENS)
        extra_tokens_strings.extend(AIRLINE_STRING_TOKENS)
        extra_tokens_strings.extend(IDENTIFIER_TOKENS)

        if add_sql_tokens:
            # A) whitespace-aware keyword tokens
            kw_with_space, kw_plain = _keyword_addedtokens_with_space(SQL_COMMAND_TOKENS)

            # B) suffix tokens, dot and comma
            suffix_tokens = _suffix_addedtokens()
            dot_token = _dot_addedtoken()
            comma_token = _comma_addedtoken()

            # C) Plain strings as SQL variable names
            plain_strings_to_add = []
            vocab = self.tokenizer.get_vocab()
            for s in extra_tokens_strings:
                if s not in vocab:
                    plain_strings_to_add.append(s)
            pt_with_space, pt_plain = _keyword_addedtokens_with_space(plain_strings_to_add)

            n1 = self.tokenizer.add_tokens([dot_token, comma_token] + suffix_tokens + kw_with_space + kw_plain, special_tokens=False)
            n2 = 0
            if plain_strings_to_add:
                n2 = self.tokenizer.add_tokens(pt_with_space + pt_plain, special_tokens=False)

            if (n1 + n2) > 0:
                self.tokenizer.save_pretrained('t5-small-sqltok')

        self.process_data(data_folder, split)
        print("After adding new tokens:")
        print(self.compute_stats())

    def process_data(self, data_folder, split):
        # TODO
        with open(os.path.join(data_folder, f"{split}.nl"), 'r') as f:
            inputs = f.readlines()
        if split != "test":
            with open(os.path.join(data_folder, f"{split}.sql"), 'r') as f:
                outputs = f.readlines()
        else:
            outputs = None
        
        if split != "test":
            for item in zip(inputs, outputs):
                self.dataset.append((self.tokenizer(item[0], return_tensors="pt").input_ids,
                                     self.tokenizer(item[1], return_tensors="pt").input_ids,
                                     None))
        else:
            for item in inputs:
                self.dataset.append((self.tokenizer(item, return_tensors="pt").input_ids, None))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]
        
    def compute_stats(self):
        """
        Returns a dict with:
          - num_examples
          - mean_nl_len   (encoder token length)
          - mean_sql_len  (decoder/label token length; 0 if test split)
          - vocab_nl      (unique token IDs seen in encoder)
          - vocab_sql     (unique token IDs seen in decoder; 0 if test split)
        """
        enc_lens = []
        dec_lens = []
        enc_vocab = set()
        dec_vocab = set()

        for tup in self.dataset:
            # tuple shapes:
            #  - train/dev: (enc_ids, dec_ids)
            #  - test:      (enc_ids, None)
            enc, dec = tup[0], tup[1]
            if enc is not None:
                if enc.dim() == 2:  # (1, T) -> (T,)
                    enc = enc.squeeze(0)
                enc_lens.append(enc.numel())
                enc_vocab.update(int(t) for t in enc)

            if dec is not None:
                if isinstance(dec, torch.Tensor):
                    if dec.dim() == 2:
                        dec = dec.squeeze(0)
                    dec_lens.append(dec.numel())
                    dec_vocab.update(int(t) for t in dec)

        stats = {
            "num_examples": len(self.dataset),
            "mean_nl_len": float(sum(enc_lens) / len(enc_lens)) if enc_lens else 0.0,
            "mean_sql_len": float(sum(dec_lens) / len(dec_lens)) if dec_lens else 0.0,
            "vocab_nl": len(enc_vocab),
            "vocab_sql": len(dec_vocab) if dec_lens else 0,
        }
        return stats

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    # TODO
    # Dynamic batching with padding and correct mask
    # Collect encoder and decoder sequences
    encoder_seqs = [item[0].squeeze(0) for item in batch]
    decoder_seqs = [item[1].squeeze(0) for item in batch]
    # Encoder: pad to BxT
    encoder_ids = pad_sequence(encoder_seqs, batch_first=True, padding_value=PAD_IDX)
    # Mask: 1 for unpadded, 0 for padded
    encoder_mask = (encoder_ids != PAD_IDX).long()

    # Decoder: pad to BxT'
    decoder_inputs = pad_sequence(decoder_seqs, batch_first=True, padding_value=PAD_IDX)
    B, Tp = decoder_inputs.size()

    # Targets are the unshifted labels; pads stay PAD_IDX so you can mask them
    decoder_targets = decoder_inputs  # (B, T')

    # Build decoder_inputs by shift-right with your chosen start token
    start_col = torch.full(
        (B, 1), PAD_IDX, dtype=decoder_inputs.dtype, device=decoder_inputs.device
    )
    decoder_inputs = torch.cat([start_col, decoder_inputs[:, :-1]], dim=1)  # (B, T')


    # First step token for eval/generation (B,1)
    initial_decoder_inputs = start_col
    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    # TODO
    # Encoder: pad to BxT
    encoder_ids = pad_sequence([item[0].squeeze(0) for item in batch], batch_first=True, padding_value=PAD_IDX)
    # Mask: 1 for unpadded, 0 for padded
    encoder_mask = (encoder_ids != PAD_IDX).long()

    B, Tp = encoder_ids.size()

    # Build decoder_inputs by shift-right with your chosen start token
    start_col = torch.full(
        (B, 1), PAD_IDX, dtype=encoder_ids.dtype, device=encoder_ids.device
    )

    return encoder_ids, encoder_mask, start_col

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader, dset.tokenizer

def load_t5_data(batch_size, test_batch_size):
    train_loader, tokenizer = get_dataloader(batch_size, "train")
    dev_loader, tokenizer = get_dataloader(test_batch_size, "dev")
    test_loader, tokenizer = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader, tokenizer


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    # TODO
    return train_x, train_y, dev_x, dev_y, test_x