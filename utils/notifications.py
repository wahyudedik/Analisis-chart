import logging
import asyncio
from telegram import Bot

class NotificationProvider:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.token = self.config.get('notifications', {}).get('telegram_token')
        self.chat_id = self.config.get('notifications', {}).get('telegram_chat_id')
        self.bot = Bot(token=self.token) if self.token else None

    async def send_telegram_signal(self, symbol, signal):
        """Sends a trading signal to a Telegram chat."""
        if not self.bot or not self.chat_id:
            self.logger.warning("Telegram notification not configured")
            return

        action = signal['action']
        confidence = signal['confidence']
        entry = signal.get('entry_price', 'N/A')
        sl = signal.get('stop_loss', 'N/A')
        tp = signal.get('take_profit', 'N/A')
        rationale = signal.get('rationale', '')

        emoji = "🚀" if action == "Buy" else ("🔻" if action == "Sell" else "⚖️")
        message = (
            f"{emoji} *SIGNAL TRADING: {symbol}*\n\n"
            f"*Action:* {action}\n"
            f"*Confidence:* {confidence*100:.1f}%\n"
            f"*Entry:* {entry:.2f}\n"
            f"*Stop Loss:* {sl:.2f}\n"
            f"*Take Profit:* {tp:.2f}\n\n"
            f"*Rationale:* {rationale}"
        )

        try:
            await self.bot.send_message(chat_id=self.chat_id, text=message, parse_mode='Markdown')
            self.logger.info(f"Telegram signal sent for {symbol}")
        except Exception as e:
            self.logger.error(f"Error sending Telegram message: {e}")

    def send_signal(self, symbol, signal):
        """Sync wrapper for sending telegram signal."""
        if self.token and self.chat_id:
            asyncio.run(self.send_telegram_signal(symbol, signal))
