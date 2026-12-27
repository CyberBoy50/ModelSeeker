# Lesson 2 — Layers aur attention kya karte hain?

Model ke andar **layers** ek ke upar ek rakhi hoti hain, jaise
building ki manzilein. GPT-2 mein 12 layers hain, bare models mein
80 se zyada.

## Har layer ke do hisse

1. **Attention** — ye dekhta hai ke konsa lafz kis lafz se jurra hai.
   "Ali ne ball uthai aur **us ne** phenk di" — "us" kis ki taraf
   ishara hai? Attention yahi rishta pakarta hai. Har layer mein
   kai **heads** hote hain, har head ek alag rishta dekhta hai.
2. **MLP (feed-forward)** — ye model ki "yaad-dasht" hai. Facts aur
   patterns yahan store hote hain.

## Andar jhank kar dekho

```
python modelseeker.py tensors gpt2
```

Tumhein har layer ke tensors nazar ayenge:

- `h.0.attn.c_attn.weight` — layer 0 ka attention
- `h.0.mlp.c_fc.weight` — layer 0 ki yaad-dasht
- `wte.weight` — token dictionary (embedding), sab se bari file
- `h.11...` — akhri layer, jawab ke sab se qareeb

Note karo: sirf file ka **header** download hua hai, poori 500 MB
weights nahi. Phir bhi poora naksha mil gaya — yahi reverse
engineering ki pehli seedhi hai.

## Socho

Agar layer 0 ka attention band kar dein to kya hoga? Agli lesson
mein khud kar ke dekhenge.
