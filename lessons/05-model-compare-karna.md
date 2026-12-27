# Lesson 5 — Model compare karna: developer model kaise chunta hai

Jab developer ko apni app ke liye AI model chunna hota hai, woh sirf
"konsa zyada smart hai" nahi dekhta. Woh teen cheezein side by side
rakhta hai:

1. **Context window** — model ek waqt mein kitna text parh sakta hai.
   GPT-2 sirf 1,024 tokens, Qwen2.5-0.5B 32,768 tokens. Lambi document
   parhni hai to chhota context wala model kaam nahi karega, chahe woh
   kitna hi acha kyun na ho.

2. **Cost** — API par model chalana kitna mehenga hai. Rate hamesha
   provider ki price page se lo, andaza kabhi na lagao. ModelSeeker
   mein `--price-a` aur `--price-b` se rate do (USD per 1M tokens),
   woh hisaab kar dega ke tumhare tokens par kitna kharcha ayega.

3. **Latency** — jawab kitni dair mein ata hai. Bara model aam tor par
   slow hota hai. `--endpoint-a` se apna endpoint do, ModelSeeker 3
   chhoti requests bhej kar darmiyani (median) waqt naap dega.

Saath mein size bhi dekho: model laptop par chalana hai to file size
aur RAM dekhni parti hai. Aur license: model istemal karne ki ijazat
kin sharton par hai.

## Khud try karo

```
python modelseeker.py compare-models gpt2 Qwen/Qwen2.5-0.5B
```

Phir prices add kar ke dekho:

```
python modelseeker.py compare-models gpt2 Qwen/Qwen2.5-0.5B --price-a 0.20 --price-b 0.60 --tokens 2000000
```

Sawal: agar tumhein ek dukaan ka chatbot banana ho jo Urdu mein jawab
de aur sasta bhi ho, tum in dono mein se konsa chunoge, aur kyun?
