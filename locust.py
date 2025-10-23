import asyncio
import random
import time
from telegram import Message
from bot import answer_question

# ===== Soxta foydalanuvchi va xabar klasslari =====

class DummyUser:
    def __init__(self, user_id):
        self.id = user_id
        self.first_name = f"User{user_id}"
        self.last_name = ""
        self.username = f"user_{user_id}"

class DummyMessage:
    def __init__(self, text, user_id):
        self.text = text
        self.chat_id = user_id

    async def reply_text(self, text, **kwargs):
        print(f"🤖 Javob [{self.chat_id}]: {text[:80]}...")

    async def reply_chat_action(self, action):
        pass

class DummyUpdate:
    def __init__(self, text, user_id):
        self.effective_user = DummyUser(user_id)
        self.message = DummyMessage(text, user_id)

class DummyContext:
    bot = None


# ===== Asosiy sinov funksiyasi =====
async def simulate_user(user_id, messages):
    """Bitta foydalanuvchining ketma-ket yozishini simulyatsiya qiladi"""
    for msg in messages:
        update = DummyUpdate(msg, user_id)
        start = time.time()
        await answer_question(update, DummyContext())
        elapsed = time.time() - start
        print(f"⏱ User {user_id}: {msg[:30]}... ({elapsed:.2f}s)\n")
        await asyncio.sleep(random.uniform(0.5, 1.5))  # har xabardan keyin kutish


async def main():
    messages = [
        "Salom",
        "Qaysi xizmatlar mavjud?",
        "Narxlar haqida ma’lumot bering.",
        "Mehmonxona manzili qayerda?",
        "Nonushta necha soatgacha?"
    ]

    user_count = 100  # 10 foydalanuvchi
    tasks = [
        asyncio.create_task(simulate_user(user_id, messages))
        for user_id in range(1, user_count + 1)
    ]

    await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(main())

