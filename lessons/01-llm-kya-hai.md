# Lesson 1 — LLM kya hai?

LLM ka matlab hai **Large Language Model**. Ye ek bohat bara maths ka
system hai jo text parh kar agla lafz (asal mein agla *token*) guess
karna seekhta hai.

## Teen cheezein yaad rakho

1. **Weights** — model ke andar karoron numbers hain. Yahi us ka
   "dimagh" hai. Ye numbers ek file mein hote hain, aksar
   `.safetensors` file mein.
2. **Tokens** — model lafz nahi parhta, lafzon ke tukre parhta hai.
   "student" ek token hai, "kaise" do tukron mein toot jata hai.
   Khud dekho:
   `python modelseeker.py tokens gpt2 "AI kaise kaam karta hai?"`
3. **Training** — model ne karoron pages parh kar ye numbers adjust
   kiye hain. Training mehngi hai, lekin trained model ko *dekhna*
   aur *samajhna* muft hai — yahi ModelSeeker karta hai.

## Open model vs closed model

- **Open model** (GPT-2, Qwen, Llama, DeepSeek): weights file download
  ho jati hai. Tum usay khol sakte ho, andar dekh sakte ho, change
  kar sakte ho.
- **Closed model** (ChatGPT, Claude, Gemini): weights company ke
  server par hain. User ko sirf jawab milta hai, file kabhi nahi
  milti. In ko download ya reverse engineer karna mumkin nahi —
  jo tool ye dawa kare, woh jhoot bol raha hai.

## Khud try karo

```
python modelseeker.py info gpt2
python modelseeker.py info Qwen/Qwen2.5-0.5B
```

Dono ke layers, heads aur size compare karo. Konsa model bara hai?
