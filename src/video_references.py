"""Bounded one-use Telegram file references; no retained videos or descriptions."""
import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import secrets


@dataclass(frozen=True)
class VideoReference:
    user_id: int
    chat_id: int
    file_id: str
    expires: float
    timer: asyncio.TimerHandle


class VideoReferences:
    def __init__(self, ttl=600):
        self.ttl = ttl
        self._items = OrderedDict()

    def __len__(self):
        return len(self._items)

    def _remove(self, key):
        item = self._items.pop(key, None)
        if item is not None:
            item.timer.cancel()
        return item

    def put(self, user_id, chat_id, file_id):
        if not isinstance(file_id, str) or not file_id.strip() or len(file_id.encode('utf-8')) > 1024:
            raise ValueError('Invalid video reference.')
        while len(self._items) >= 32:
            self._remove(next(iter(self._items)))
        key = secrets.token_urlsafe(18)
        loop = asyncio.get_running_loop()
        timer = loop.call_later(self.ttl, self._remove, key)
        self._items[key] = VideoReference(user_id, chat_id, file_id, loop.time() + self.ttl, timer)
        return key

    def get(self, key, user_id, chat_id):
        item = self._items.get(key)
        if item is None:
            return None
        if asyncio.get_running_loop().time() >= item.expires:
            self._remove(key)
            return None
        if (item.user_id, item.chat_id) != (user_id, chat_id):
            return None
        return item.file_id

    def claim(self, key, user_id, chat_id):
        file_id = self.get(key, user_id, chat_id)
        if file_id is not None:
            self._remove(key)
        return file_id

    def close(self):
        for key in list(self._items):
            self._remove(key)
