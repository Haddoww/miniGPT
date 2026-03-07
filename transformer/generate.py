def generate(model, prompt, char_to_idx, idx_to_char, max_new_tokens=200, temperature=0.7):
    model.eval()
    device = next(model.parameters()).device

    # 1. Encode your prompt string into a list of indices using char_to_idx
    #    then convert to a torch tensor of shape (1, T) and move to device
    encoded = [char_to_idx[char] for char in prompt]
    idx = torch.tensor(encoded, dtype=torch.long, device=device).unsqueeze(0)

    #.unsqueeze changes the tensor dimension

    with torch.no_grad():
        for _ in range(max_new_tokens):

            # 2. Crop idx to the last context_length tokens if it gets too long
            idx_cond = idx[:, -model.context_length:]

            # 3. Forward pass through the model
            logits = model.forward(idx_cond)

            # 4. Grab only the last timestep's logits — shape should be (1, vocab_size)
            logits = logits[:, -1, :]

            #temperature
            logits = logits / temperature

            # 5. Convert to probabilities with softmax
            probs = torch.softmax(logits, dim=-1)

            # 6. Sample the next token index from the distribution
            next_token = torch.multinomial(probs, num_samples=1)

            # 7. Append next_token to idx
            idx = torch.cat((idx, next_token), dim=1)


    # 8. Decode idx back to a string using idx_to_char
    out = []
    for i in idx[0]:
      out.append(idx_to_char[i.item()])

    new_out = "".join(out)
    return new_out
    #.item is needed to turn the pytorch tensor into an int for the python dict
