from __future__ import annotations

import json
import os
from typing import Any

from app.utils.logger import debug_logger, error_logger


class PersonaStore:
    """
    Паспорт Протоса: имя, директива, черты, знание о создателе.
    """

    DEFAULT_PATH = 'data/persona.json'


    def __init__(self, path: str = DEFAULT_PATH) -> None:
        self.path = path
        self.data: dict[str, Any] = {}


    def load(self) -> dict[str, Any]:
        if not os.path.exists(self.path):
            self.data = {}
            debug_logger.debug('persona.json не найден')
            return self.data
        try:
            with open(self.path, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            self.data = raw if isinstance(raw, dict) else {}
            self._normalize()
            debug_logger.debug('persona загружена')
        except (json.JSONDecodeError, OSError) as e:
            error_logger.error(f'Ошибка загрузки persona: {e}')
            self.data = {}
        return self.data


    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or 'data', exist_ok=True)
        try:
            with open(self.path, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            debug_logger.debug('persona сохранена')
        except OSError as e:
            error_logger.error(f'Ошибка сохранения persona: {e}')


    def _normalize(self) -> None:
        """
        Старый формат (creator_aliases, address_creator_as)
        и новый (creator: {canonical_name, aliases, address_as}).
        """

        d = self.data
        creator = d.get('creator')
        if not isinstance(creator, dict):
            creator = {}
            d['creator'] = creator

        if not creator.get('aliases'):
            old = d.get('creator_aliases') or []
            if old:
                creator['aliases'] = list(old)

        if not creator.get('address_as'):
            pref = d.get('address_creator_as')
            if pref:
                creator['address_as'] = pref

        if not creator.get('canonical_name') and isinstance(d.get('creator'), str):
            pass

        aliases = list(creator.get('aliases') or [])
        if aliases:
            d['creator_aliases'] = aliases
        if creator.get('address_as'):
            d['address_creator_as'] = creator['address_as']


    @property
    def name(self) -> str:
        return str(self.data.get('name') or self.data.get('full_name') or 'Протос')


    @property
    def description(self) -> str:
        return str(
            self.data.get('description')
            or self.data.get('identity')
            or 'Локальный ИИ-ассистент. Учится языку, помнит контекст, помогает создателю.'
        )


    @property
    def directive(self) -> str:
        return str(
            self.data.get('directive')
            or 'Учиться понимать язык, помнить важный контекст и помогать создателю.'
        )


    def creator_canonical(self) -> str | None:
        c = self.data.get('creator')
        if isinstance(c, dict) and c.get('canonical_name'):
            return str(c['canonical_name'])
        return None


    def creator_aliases(self) -> list[str]:
        c = self.data.get('creator')
        if isinstance(c, dict):
            return list(c.get('aliases') or [])
        return list(self.data.get('creator_aliases') or [])


    def address_creator_as(self) -> str | None:
        c = self.data.get('creator')
        if isinstance(c, dict) and c.get('address_as'):
            return str(c['address_as'])
        return self.data.get('address_creator_as')


    def update_creator_facing(
            self,
            *,
            canonical: str | None = None,
            aliases: list[str] | None = None,
            address_as: str | None = None,
    ) -> None:
        """
        Обновить блок creator и зеркала старых ключей.
        """

        if not isinstance(self.data.get('creator'), dict):
            self.data['creator'] = {}
        c = self.data['creator']
        if canonical:
            c['canonical_name'] = canonical
        if aliases is not None:
            seen: set[str] = set()
            ordered: list[str] = []
            for a in aliases:
                key = a.strip()
                if not key:
                    continue
                low = key.lower()
                if low in seen:
                    continue
                seen.add(low)
                ordered.append(key)
            c['aliases'] = ordered
            self.data['creator_aliases'] = ordered
        if address_as:
            c['address_as'] = address_as
            self.data['address_creator_as'] = address_as
        self.save()
