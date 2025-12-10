# Import the neccessary packages
import csv
import time
import math
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
import torch.optim as optim

# Load the raw graphemes and phonemes
graphemes, phonemes = [], []

with open("nlp2-a4.train") as file:

  reader = csv.reader(file, delimiter="\t")

  for row in reader:
    graphemes.append(row[0])
    phonemes.append(row[1].replace(" ", ""))

# Create Vocabulary Mappings

# from input character to id
unique_graphemes = sorted(list(set("".join(graphemes))))
grapheme_to_id = {"<pad>": 0, "<sos>": 1, "<eos>": 2}
grapheme_to_id.update({value: index+3 for index, value in enumerate(unique_graphemes)})


# Calculate the vocabulory size
vocab_size = len(grapheme_to_id)

# from output character to id
unique_phonemes = sorted(list(set("".join(phonemes))))

phoneme_to_id = {"<pad>": 0, "<sos>": 1, "<eos>": 2}
phoneme_to_id.update({value: index+3 for index, value in enumerate(unique_phonemes)})

# from id to output character
id_to_phoneme = {value: key for key, value in phoneme_to_id.items()}


# Create a custom dataset class inherited from the torch dataset
class GraphemeToPhonemeDataset(Dataset):
  def __init__(self, graphemes, phonemes, grapheme_to_id, phoneme_to_id):
    self.graphemes = graphemes
    self.phonemes = phonemes
    self.grapheme_to_id = grapheme_to_id
    self.phoneme_to_id = phoneme_to_id
    self.SOS_token = phoneme_to_id["<sos>"]
    self.EOS_token = phoneme_to_id["<eos>"]
    self.PAD_token = phoneme_to_id["<pad>"]

  def __len__(self):
    return len(self.graphemes)

  def __getitem__(self, index):
    grapheme_str = self.graphemes[index]
    phoneme_str = self.phonemes[index]

    # Transform the character sequence into ids
    grapheme_indices = [self.grapheme_to_id[char] for char in grapheme_str]
    phoneme_indices = [self.SOS_token] + \
                      [self.phoneme_to_id[char] for char in phoneme_str] + \
                      [self.EOS_token]

    return torch.tensor(grapheme_indices, dtype = torch.long), torch.tensor(phoneme_indices, dtype = torch.long)

def collate_functuon(batch):
  # Sort the batch by sequence length in descending order
  batch.sort(key=lambda x: len(x[0]), reverse=True)

  graphemes, phonemes = zip(*batch)

  # Get sequence lengths
  grapheme_lengths = torch.tensor([len(grapheme) for grapheme in graphemes], dtype=torch.long)
  phoneme_lengths = torch.tensor([len(phoneme) for phoneme in phonemes], dtype=torch.long)

  # Pad sequences
  padded_graphemes = nn.utils.rnn.pad_sequence(graphemes, batch_first=True, padding_value=grapheme_to_id['<pad>'])
  padded_phonemes = nn.utils.rnn.pad_sequence(phonemes, batch_first=True, padding_value=phoneme_to_id['<pad>'])

  # return the components as a dictionary
  return {
      'src': padded_graphemes,
      'src_len': grapheme_lengths,
      'trg': padded_phonemes,
      'trg_len': phoneme_lengths
  }

# Split the datasets into training and validation sets
train_graphemes, validate_graphemes, train_phonemes, validate_phonemes = train_test_split(graphemes, phonemes, test_size = 0.2, random_state=42)

# Convert the raw datasets into custom datasets
train_dataset = GraphemeToPhonemeDataset(train_graphemes, train_phonemes, grapheme_to_id, phoneme_to_id)
validate_dataset = GraphemeToPhonemeDataset(validate_graphemes, validate_phonemes, grapheme_to_id, phoneme_to_id)

# Convert the custom datasets into dataloaders
train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_functuon)
validate_dataloader = DataLoader(validate_dataset, batch_size=8, shuffle=True, collate_fn=collate_functuon)

# Define the encoder class for processing the input sequence as context vectors
class Encoder(nn.Module):
    # Constructor of the class
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout, bidirectional):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers,
                            bidirectional=bidirectional, batch_first=True, dropout=dropout)
        self.fc_hidden = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, hidden_dim)
        self.fc_cell = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, hidden_dim)

    # define the forward method
    def forward(self, input_seq, input_lengths):
        embedded = self.embedding(input_seq)
        packed_embedded = nn.utils.rnn.pack_padded_sequence(embedded, input_lengths.cpu(), batch_first=True, enforce_sorted=True)
        packed_outputs, (hidden, cell) = self.lstm(packed_embedded)

        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)

        if self.lstm.bidirectional:
            hidden = self.fc_hidden(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1))
            cell = self.fc_cell(torch.cat((cell[-2,:,:], cell[-1,:,:]), dim=1))
        else:
            hidden = hidden[-1,:,:]
            cell = cell[-1,:,:]

        return outputs, hidden.unsqueeze(0), cell.unsqueeze(0) 

# Define attention mechanism to allow decoder to focus on different parts of the input sequence at each step of generating the output
class Attention(nn.Module):
    def __init__(self, encoder_hidden_dim, decoder_hidden_dim):
        super().__init__()
        self.attn = nn.Linear(encoder_hidden_dim + decoder_hidden_dim, decoder_hidden_dim)
        self.v = nn.Linear(decoder_hidden_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs, mask):
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]

        hidden = hidden.repeat(src_len, 1, 1).permute(1, 0, 2)

        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))

        attention = self.v(energy).squeeze(2)
        attention = attention.masked_fill(mask == 0, -1e10)

        return torch.softmax(attention, dim=1)

# Define the decoder class for processing the context vectors as output sequences
class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout, attention):
        super().__init__()
        self.output_dim = vocab_size
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim + (hidden_dim * 2 if attention else 0), hidden_dim, num_layers=num_layers,
                            batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear(embedding_dim + hidden_dim + (hidden_dim * 2 if attention else 0), vocab_size)
        self.attention = attention

    def forward(self, input, hidden, cell, encoder_outputs, mask):

        embedded = self.embedding(input)

        a = self.attention(hidden[-1].unsqueeze(0), encoder_outputs, mask)
        a = a.unsqueeze(1) 

        weighted_encoder_outputs = torch.bmm(a, encoder_outputs)

        rnn_input = torch.cat((embedded, weighted_encoder_outputs), dim=2) 

        output, (hidden, cell) = self.lstm(rnn_input, (hidden, cell))

        prediction = self.fc_out(torch.cat((output.squeeze(1), weighted_encoder_outputs.squeeze(1), embedded.squeeze(1)), dim=1))

        return prediction, hidden, cell, a.squeeze(1)


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, pad_idx):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.pad_idx = pad_idx

    def create_mask(self, src):
        mask = (src != self.pad_idx).permute(0, 1)
        return mask

    def forward(self, src, src_lengths, trg, teacher_forcing_ratio=0.5):

        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim

        outputs = torch.zeros(trg_len, batch_size, trg_vocab_size).to(src.device)

        encoder_outputs, hidden, cell = self.encoder(src, src_lengths)

        mask = self.create_mask(src)

        input = trg[:, 0].unsqueeze(1) 

        for t in range(1, trg_len):
            output, hidden, cell, _ = self.decoder(input, hidden, cell, encoder_outputs, mask)
            outputs[t] = output

            teacher_force = torch.rand(1).item() < teacher_forcing_ratio

            top1 = output.argmax(1)

            input = trg[:, t].unsqueeze(1) if teacher_force else top1.unsqueeze(1)

        return outputs[1:].permute(1, 0, 2) 
    
# Set the hyperparameters
INPUT_DIM = vocab_size
OUTPUT_DIM = len(phoneme_to_id)
ENC_EMB_DIM = 256
DEC_EMB_DIM = 256
HID_DIM = 512
ENC_N_LAYERS = 2
DEC_N_LAYERS = 1
ENC_DROPOUT = 0.5
DEC_DROPOUT = 0.5
BIDIRECTIONAL = True
PAD_IDX = grapheme_to_id['<pad>']

# Instantiate attention, encoder, decoder, and Seq2Seq
ENC_OUTPUT_DIM = HID_DIM * 2 if BIDIRECTIONAL else HID_DIM
attn = Attention(ENC_OUTPUT_DIM, HID_DIM)
enc = Encoder(INPUT_DIM, ENC_EMB_DIM, HID_DIM, ENC_N_LAYERS, ENC_DROPOUT, BIDIRECTIONAL)
dec = Decoder(OUTPUT_DIM, DEC_EMB_DIM, HID_DIM, DEC_N_LAYERS, DEC_DROPOUT, attn)

model = Seq2Seq(enc, dec, PAD_IDX)


# Initialize weights (often helps with stability)
def init_weights(m):
    for name, param in m.named_parameters():
        if 'weight' in name:
            nn.init.normal_(param.data, mean=0, std=0.01)
        else:
            nn.init.constant_(param.data, 0)

model.apply(init_weights)

# Define optimizer and loss function
optimizer = optim.Adam(model.parameters())
# Ignore predictions for padding tokens in the target sequence
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

# Choose device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
criterion = criterion.to(device)

print(f'The model has {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters')

def train(model, dataloader, optimizer, criterion, clip, teacher_forcing_ratio, device):
    model.train()
    epoch_loss = 0

    for i, batch in enumerate(dataloader):
        src = batch['src'].to(device)
        src_len = batch['src_len'].to(device)
        trg = batch['trg'].to(device)

        optimizer.zero_grad()

        output = model(src, src_len, trg, teacher_forcing_ratio)

        output_dim = output.shape[-1]
        output = output.reshape(-1, output_dim)
        trg = trg[:, 1:].reshape(-1)

        loss = criterion(output, trg)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(dataloader)

def evaluate(model, dataloader, criterion, device):
    model.eval()
    epoch_loss = 0

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            src = batch['src'].to(device)
            src_len = batch['src_len'].to(device)
            trg = batch['trg'].to(device)

            output = model(src, src_len, trg, 0)

            output_dim = output.shape[-1]
            output = output.reshape(-1, output_dim)
            trg = trg[:, 1:].reshape(-1)

            loss = criterion(output, trg)

            epoch_loss += loss.item()

    return epoch_loss / len(dataloader)

N_EPOCHS = 10
CLIP = 1.0
TEACHER_FORCING_RATIO = 0.5

best_valid_loss = float('inf')

for epoch in range(N_EPOCHS):
    start_time = time.time()

    train_loss = train(model, train_dataloader, optimizer, criterion, CLIP, TEACHER_FORCING_RATIO, device)
    valid_loss = evaluate(model, validate_dataloader, criterion, device)

    end_time = time.time()

    epoch_mins = int((end_time - start_time) / 60)
    epoch_secs = int((end_time - start_time) % 60)

    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        torch.save(model.state_dict(), 'best_seq2seq_model.pt')

    print(f'Epoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s')
    print(f'\tTrain Loss: {train_loss:.3f} | Train PPL: {math.exp(train_loss):.3f}')
    print(f'\t Val. Loss: {valid_loss:.3f} |  Val. PPL: {math.exp(valid_loss):.3f}')


SOS_IDX = phoneme_to_id['<sos>']
EOS_IDX = phoneme_to_id['<eos>'] 

def predict(model, graphme, grapheme_to_index, index_to_phoneme, device, max_len=50):
    model.eval()

    grapheme_indices = [grapheme_to_id[char] for char in graphme]
    input_tensor = torch.tensor(grapheme_indices, dtype=torch.long).unsqueeze(0).to(device)
    lengths = torch.tensor([len(grapheme_indices)], dtype=torch.long)

    with torch.no_grad():
        encoder_outputs, hidden, cell = model.encoder(input_tensor, lengths)
    
    mask = model.create_mask(input_tensor)

    trg_input = torch.tensor([[SOS_IDX]], dtype=torch.long, device=device)

    predicted_phoneme_ids = []

    for _ in range(max_len):
        with torch.no_grad():
            output, hidden, cell, _ = model.decoder(trg_input, hidden, cell, encoder_outputs, mask)
            pred_token_id = output.argmax(1).item()
            predicted_phoneme_ids.append(pred_token_id)
            if pred_token_id == EOS_IDX:
              break
            trg_input = torch.tensor([[pred_token_id]], dtype=torch.long, device=device)

    predicted_phonemes = [id_to_phoneme[idx] for idx in predicted_phoneme_ids if idx not in (SOS_IDX, EOS_IDX)]  

    return " ".join(predicted_phonemes)    

with open("nlp2-a4.test") as input_file:
  with open('a4-encoder-decoder.predictions', 'wt') as output_file:
    for row in input_file:
      grapheme = row.strip()
      prediction = predict(model, grapheme, grapheme_to_id, id_to_phoneme, device)
      print(f"{grapheme}\t{prediction}", file=output_file)