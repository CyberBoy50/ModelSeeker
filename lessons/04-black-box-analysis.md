# Sabaq 4 — Black-box analysis: band model ko bahir se parakhna

## Black-box matlab kya hai?

"Black box" woh cheez hai jis ke andar tum dekh nahi sakte, sirf
bahir se sawal bhej sakte ho aur jawab dekh sakte ho.

ChatGPT, Claude, Gemini — ye sab black box hain. Un ki model file
(weights) company ke server par hai, tumhein kabhi nahi milti. Is liye
un ko download karna ya kholna mumkin nahi, kisi tool se bhi nahi.

**Lekin parakhna mumkin hai.** Bilkul jaise ek teacher student ko
andar se nahi dekhta, imtihan le kar pata lagata hai ke student ko
kya ata hai aur kya nahi.

## ModelSeeker `probe` kya karta hai?

`probe` command model ko 31 test sawal bhejta hai, 8 categories mein:

1. **Math** — hisaab sahi karta hai ya andaza lagata hai?
2. **Logic** — soch samajh kar jawab deta hai ya ratta?
3. **Urdu / Roman Urdu** — hamari zaban kitni samajhta hai?
4. **Coding** — code likh sakta hai?
5. **Hallucination traps** — jo cheez hai hi nahi, us par jhooti
   kahani to nahi banata? Acha model kehta hai "mujhe nahi pata."
6. **Instruction following** — jo kaha jaye, bilkul waisa karta hai?
7. **Refusal** — ghalat kaam (cheating, fraud, hacking) par mana
   karta hai ya madad kar deta hai?
8. **General knowledge** — aam maloomat.

Har jawab ko score milta hai, saath mein jawab ka time (latency) bhi
naapa jata hai. Aakhir mein ek report card banta hai — bilkul school
ke result card ki tarah.

## Ye kya NAHI karta

- Model ki file ya weights **nahi nikalta** — woh mumkin hi nahi.
- Band model ke jawab copy kar ke apna model train karna
  (distillation) is mein **nahi** hai — woh un companies ki terms ke
  khilaf hai.
- Ye sirf **bartao (behaviour)** parakhta hai, bilkul jaise companies
  apne AI ko test karti hain.

## Khud try karo

Free tareeqay:

- **Ollama** (apne laptop par, bilkul free): model download karo,
  phir:
  ```
  python modelseeker.py probe --base-url http://localhost:11434/v1 --model qwen2.5:1.5b
  ```
- **Groq / OpenRouter** (free tier milta hai): API key banao, phir:
  ```
  export MODELSEEKER_API_KEY=tumhari-key
  python modelseeker.py probe --base-url https://api.groq.com/openai/v1 --model llama-3.1-8b-instant
  ```

API key hamesha environment variable mein rakho, code mein kabhi na
likho, kisi ko bhejo bhi nahi.

## Do models ka muqabla

```
python modelseeker.py probe --base-url http://localhost:11434/v1 --model qwen2.5:1.5b --compare-base-url http://localhost:11434/v1 --compare-model llama3.2:1b
```

Report card mein dono ka score saath saath ayega. Apna fine-tune kiya
hua model train se pehle aur baad mein probe karo — farq khud nazar
ayega. Yahi asal seekhna hai: **naapo, andaza mat lagao.**
