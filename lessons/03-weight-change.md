# Lesson 3 — Weight change karne se kya hota hai?

Model ka har number (weight) ek chhoti si setting hai. Ek tensor ko
zero karna matlab model ke dimagh ka ek hissa band kar dena.

## Experiment (chhoti file par)

Pehle test wali chhoti file banao aur us ke numbers dekho:

```
python tests/test_roundtrip.py
python modelseeker.py stats tests/tiny.safetensors
```

Ab ek tensor band karo aur farq dekho:

```
python modelseeker.py edit tests/tiny.safetensors --tensor h.0.attn.c_attn.weight --scale 0.0 --out modified.safetensors
python modelseeker.py compare tests/tiny.safetensors modified.safetensors
```

`compare` batayega ke sirf wahi tensor badla, baqi sab waisa ka waisa.

## Asal model par ye karne se kya hota hai?

- Ek attention head band karo → model kuch rishtay bhool jata hai,
  jawab thora bigarta hai.
- Ek poori layer zero karo → jawab aksar bilkul toot jata hai.
- Embedding ka ek token zero karo → model woh lafz "bhool" jata hai.

Yahi technique researchers use karte hain ye samajhne ke liye ke
model ke andar konsa hissa kya kaam karta hai. Isay **ablation**
kehte hain.

## Hifazat

- Hamesha copy par experiment karo, asal file mehfooz rakho
  (`--out` nayi file banata hai, asal nahi badalti).
- Har model ki license parho. Kuch models sirf research ke liye
  hote hain.
- Fine-tuning (model ko apne data par dobara sikhana) ModelSeeker
  ke v2 mein ayega. v1 mein hum sirf dekhte aur haath se badalte hain.
