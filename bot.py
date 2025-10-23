import os
import json
import logging
import time
from datetime import datetime
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application, CommandHandler, MessageHandler, ContextTypes,
    filters, ConversationHandler
)
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from functools import lru_cache
from openai import AsyncOpenAI

# ---------- Load environment ----------
load_dotenv()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ADMIN_CHAT_ID = int(os.getenv("ADMIN_CHAT_ID"))

if not TELEGRAM_TOKEN or not ADMIN_CHAT_ID:
    raise ValueError("Set TELEGRAM_BOT_TOKEN and ADMIN_CHAT_ID in .env")

# ---------- Logging ----------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('bot_usage.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ---------- OpenAI ----------
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
if not client.api_key:
    raise ValueError("OPENAI_API_KEY not set!")

# ---------- Load QA dataset ----------
with open("data/hotel_qa.json", "r", encoding="utf-8") as f:
    qa_dataset = json.load(f)

# ---------- Load hotel text and embeddings ----------
with open("data/hotel.txt", "r", encoding="utf-8") as f:
    full_text = f.read()

def chunk_text(text, max_words=150):
    words = text.split()
    return [" ".join(words[i:i+max_words]) for i in range(0, len(words), max_words)]

documents = chunk_text(full_text)
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# Document embeddings
embeddings = embed_model.encode(documents, convert_to_numpy=True)
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# QA dataset embeddings
qa_questions = [q['question'] for q in qa_dataset]
qa_embeddings = embed_model.encode(qa_questions, convert_to_numpy=True)
qa_index = faiss.IndexFlatL2(qa_embeddings.shape[1])
qa_index.add(qa_embeddings)

# ---------- Helper functions ----------
def log_user_activity(user, question, answer_type, elapsed_time):
    user_info = f"{user.first_name}"
    if user.last_name:
        user_info += f" {user.last_name}"
    user_info += f" (@{user.username})" if user.username else ""
    user_info += f" [ID: {user.id}]"
    logger.info(f"""
{'='*60}
{user_info}
Question: {question}
Answer Type: {answer_type}
Response Time: {elapsed_time:.2f}s
Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*60}
    """)

@lru_cache(maxsize=100)
def get_query_embedding_cached(query):
    return tuple(embed_model.encode([query], convert_to_numpy=True)[0])

def retrieve(query, k=3):
    query_vec = np.array([get_query_embedding_cached(query)])
    D, I = index.search(query_vec, k)
    return [documents[i] for i in I[0]]

def find_in_dataset(query, threshold=0.75):
    query_vec = embed_model.encode([query], convert_to_numpy=True)
    D, I = qa_index.search(query_vec, 1)
    similarity = 1 / (1 + D[0][0])
    if similarity >= threshold:
        return qa_dataset[I[0][0]]['answer']
    return None

async def generate_answer(context, query):
    prompt = f"""Answer the question based on the context below. Provide a complete, concise, and structured answer. 

Context:
{context}

Question: {query}

Answer:"""
    try:
        response = await client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=300
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error generating answer: {str(e)}"

# ---------- Conversation states ----------
WAITING_COMPLAINT = 1
WAITING_ADVICE = 2

# ---------- Bot Handlers ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    logger.info(f"New user started bot: {user.first_name} (@{user.username}) [ID: {user.id}]")
    await update.message.reply_text(
        "👋 Salom. Mendan bu mexmonxona haqida istalgan savolni so'rashingiz mumkin.\n\n"
        "/complaint - Xizmat bo'yicha shikoyatlaringiz adminga yetkaziladi.\n"
        "/advice - Mexmonxona rivoji uchun maslaxatlaringizni qoldiring.\n"
        "/contact - Bizning aloqa ma'lumotlarimiz.\n"
        "/location - Bizning manzilimiz."
    )

# QA Handler
async def answer_question(update: Update, context: ContextTypes.DEFAULT_TYPE):
    start_time = time.time()
    user = update.effective_user
    user_question = update.message.text

    await update.message.reply_chat_action("typing")

    cached_answer = find_in_dataset(user_question)
    if cached_answer:
        elapsed = time.time() - start_time
        answer = f"{cached_answer}\n\n⚡ Cached answer • ⏱ {elapsed:.2f}s"
        await update.message.reply_text(answer)
        log_user_activity(user, user_question, "Cached", elapsed)
        return

    context_chunks = retrieve(user_question)
    context_text = "\n".join(context_chunks)
    answer = await generate_answer(context_text, user_question)
    elapsed = time.time() - start_time
    answer += f"\n\n🤖 AI Generated • ⏱ {elapsed:.2f}s"
    await update.message.reply_text(answer)
    log_user_activity(user, user_question, "AI Generated", elapsed)

# Location
async def send_location_info(update: Update, context: ContextTypes.DEFAULT_TYPE):
    latitude = 41.3180
    longitude = 69.2780
    await update.message.reply_location(latitude=latitude, longitude=longitude)
    await update.message.reply_text(
        "📍 Marco Polo\nNaqqoshlik koʻchasi, 121А\n🗺 Map: https://maps.app.goo.gl/jECboDLBh7Fg97cK8"
    )

# ---------- Complaint Flow ----------
async def start_complaint(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📝 Please type your complaint. Your next message will be sent to the admin."
    )
    return WAITING_COMPLAINT

async def handle_complaint_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    complaint_text = update.message.text
    await context.bot.send_message(
        chat_id=ADMIN_CHAT_ID,
        text=f"⚠️ Complaint from {user.first_name} (@{user.username}):\n\n{complaint_text}"
    )
    await update.message.reply_text("✅ Your complaint has been sent to the admin. Thank you!")
    return ConversationHandler.END

# ---------- Advice Flow ----------
async def start_advice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "💡 Please type your advice or suggestion. Your next message will be sent to the admin."
    )
    return WAITING_ADVICE

async def handle_advice_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user = update.effective_user
    advice_text = update.message.text
    await context.bot.send_message(
        chat_id=ADMIN_CHAT_ID,
        text=f"💡 Advice from {user.first_name} (@{user.username}):\n\n{advice_text}"
    )
    await update.message.reply_text("✅ Your advice has been sent to the admin. Thank you!")
    return ConversationHandler.END

async def send_contact_info(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Send hotel contact information"""
    contact_text = (
        "📞 *Contact Information*\n\n"
        "🏨 *Marco Polo Hotel*\n"
        "📍 Address: Naqqoshlik koʻchasi, 121А, Tashkent\n"
        "📱 Phone: +998 90 123 45 67\n"
        "✉️ Email: info@marcopolo.uz\n"
        "🌐 Website: https://marcopolo.uz\n"
        "\n"
        "🗺 Map: [View on Google Maps](https://maps.app.goo.gl/jECboDLBh7Fg97cK8)"
    )

    await update.message.reply_text(contact_text, parse_mode="Markdown")


# ---------- Main ----------
if __name__ == "__main__":
    app = Application.builder().token(TELEGRAM_TOKEN).build()

    # Conversation handlers
    complaint_handler = ConversationHandler(
        entry_points=[CommandHandler("complaint", start_complaint)],
        states={
            WAITING_COMPLAINT: [MessageHandler(filters.TEXT & ~filters.COMMAND, handle_complaint_message)]
        },
        fallbacks=[]
    )
    advice_handler = ConversationHandler(
        entry_points=[CommandHandler("advice", start_advice)],
        states={
            WAITING_ADVICE: [MessageHandler(filters.TEXT & ~filters.COMMAND, handle_advice_message)]
        },
        fallbacks=[]
    )

    # Add handlers
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("location", send_location_info))
    app.add_handler(complaint_handler)
    app.add_handler(advice_handler)
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), answer_question))
    app.add_handler(CommandHandler("contact", send_contact_info))

    logger.info("🚀 Bot is running with QA + Complaint/Advice flow")
    logger.info(f"📚 Loaded {len(documents)} document chunks")
    logger.info(f"💾 Loaded {len(qa_dataset)} cached Q&A pairs")
    logger.info(f"📝 Logs will be saved to: bot_usage.log")

    app.run_polling()
