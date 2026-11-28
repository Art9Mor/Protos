from __future__ import annotations

import re
from typing import TYPE_CHECKING

from app.utils.logger import error_logger
from app.utils.yes_no import parse_yes_no

if TYPE_CHECKING:
    from app.interface.assistant import Assistant


class UserProfiles:
    """
    Профили user / owner / creator: как звать, алиасы, канон создателя.
    """


    def __init__(self, assistant: Assistant) -> None:
        self.a = assistant


    # ------------------------------------------------------------------
    # Имена создателя
    # ------------------------------------------------------------------

    def creator_names(self) -> set[str]:
        """
        Все имена/алиасы создателя в lower-case.
        """
        a = self.a
        names: set[str] = set()


        def add(value: str | None) -> None:
            if value and str(value).strip():
                names.add(str(value).strip().lower())


        add(a.creator_name)
        for x in a.creator_aliases or []:
            add(str(x))

        store = getattr(a, 'persona_store', None)
        if store is not None:
            add(store.creator_canonical())
            for x in store.creator_aliases():
                add(x)
            add(store.address_creator_as())
        else:
            persona = a.persona or {}
            c = persona.get('creator')
            if isinstance(c, dict):
                add(c.get('canonical_name'))
                for x in c.get('aliases') or []:
                    add(str(x))
                add(c.get('address_as'))
            for x in persona.get('creator_aliases') or []:
                add(str(x))
            add(persona.get('address_creator_as'))

        for uname, info in (a.known_users or {}).items():
            status = (info or {}).get('status') or a.user_statuses.get(uname)
            if status == 'creator':
                add(uname)
                for al in (info or {}).get('aliases') or []:
                    add(str(al))

        return names


    def is_creator_name(self, name: str | None) -> bool:
        if not name:
            return False
        return name.strip().lower() in self.creator_names()


    def canonical_creator_name(self) -> str:
        a = self.a
        if a.creator_name:
            return a.creator_name
        store = getattr(a, 'persona_store', None)
        if store is not None:
            c = store.creator_canonical()
            if c:
                return c
        persona = a.persona or {}
        c = persona.get('creator')
        if isinstance(c, dict) and c.get('canonical_name'):
            return str(c['canonical_name'])
        if isinstance(c, str) and c.strip():
            return c.strip()
        return 'Создатель'


    def resolve_to_canonical_user(self, name: str) -> str:
        if self.is_creator_name(name):
            return self.canonical_creator_name()
        low = name.strip().lower()
        for uname, info in (self.a.known_users or {}).items():
            if uname.lower() == low:
                return uname
            for al in (info or {}).get('aliases') or []:
                if str(al).strip().lower() == low:
                    return uname
        return name


    def address_name(self) -> str:
        """
        Как обращаться к текущему собеседнику.
        """

        a = self.a
        name = a.current_speaker or a.user_name
        if not name:
            return self.canonical_creator_name()

        if a.user_role == 'creator' or self.is_creator_name(name):
            return a.preferred_name or name

        rec = a.known_users.get(name) or {}
        return rec.get('preferred_name') or name


    # ------------------------------------------------------------------
    # «Зови меня …»
    # ------------------------------------------------------------------

    def handle_add_alias(self, text: str, lang: str) -> str | None:
        """
        Creator: алиас + preferred.
        User/owner: только preferred/aliases своей учётки.
        """

        a = self.a
        if not a.current_speaker:
            return None

        low = text.lower().strip()
        m = re.search(
            r'(?:зови\s+меня|называй\s+меня|мне\s+можно\s+звать|'
            r'меня\s+также\s+зовут|меня\s+ещё\s+зовут|меня\s+еще\s+зовут)\s+'
            r'([A-Za-zА-ЯЁа-яё]{2,40})',
            low,
            re.IGNORECASE,
        )
        if not m:
            return None

        alias = m.group(1).strip()
        if alias.isascii():
            alias = alias[:1].upper() + alias[1:]
        else:
            alias = alias.capitalize()

        if alias.lower() in {
            'создатель', 'друг', 'пожалуйста', 'просто', 'теперь',
            'пользователь', 'владелец',
        }:
            return None

        is_creator = a.user_role == 'creator' or self.is_creator_name(a.current_speaker)

        if is_creator:
            known = self.creator_names()
            if alias.lower() in known or alias.lower() == (a.preferred_name or '').lower():
                a.preferred_name = alias
                self.sync_creator_identity_files()
                if lang == 'ru':
                    return f'Хорошо, буду звать тебя {alias}.'
                return f'Alright, I will call you {alias}.'
            a.pending_rename = {'candidate': alias, 'scope': 'creator'}
        else:
            key = self.resolve_to_canonical_user(a.current_speaker)
            rec = a.known_users.setdefault(
                key, {'status': a.user_statuses.get(key, 'user'), 'relations': {}, 'aliases': []},
            )
            aliases = rec.setdefault('aliases', [])
            if alias.lower() in {str(x).lower() for x in aliases} or alias.lower() == key.lower():
                rec['preferred_name'] = alias
                a.save_user_statuses()
                if lang == 'ru':
                    return f'Хорошо, буду звать тебя {alias}.'
                return f'Alright, I will call you {alias}.'
            a.pending_rename = {'candidate': alias, 'scope': 'user', 'user_key': key}

        if lang == 'ru':
            return f'«{alias}» — это твоё новое имя? Запомнить его и дальше звать тебя так?'
        return f'Is «{alias}» your new name? Should I remember it and call you that?'


    def handle_rename_confirm(self, text: str, lang: str) -> str | None:
        a = self.a
        if not a.pending_rename:
            return None

        info = a.pending_rename
        candidate = info.get('candidate')
        scope = info.get('scope', 'creator')
        user_key = info.get('user_key')

        answer = parse_yes_no(text)
        if answer is None:
            if lang == 'ru':
                return 'Запомнить это имя? (Да/Нет)'
            return 'Save this name? (Yes/No)'

        a.pending_rename = None

        if answer == 'no':
            if lang == 'ru':
                return 'Хорошо, ничего не меняю.'
            return 'Okay, I will not change anything.'

        if scope == 'creator':
            if not a.creator_aliases:
                a.creator_aliases = []
            if candidate.lower() not in {x.lower() for x in a.creator_aliases}:
                a.creator_aliases.append(candidate)

            canonical = self.canonical_creator_name()
            info = a.known_users.setdefault(
                canonical, {'status': 'creator', 'relations': {}, 'aliases': []},
            )
            al = info.setdefault('aliases', [])
            if candidate not in al and candidate.lower() != canonical.lower():
                al.append(candidate)

            a.preferred_name = candidate
            self.sync_creator_identity_files()
        else:
            key = user_key or self.resolve_to_canonical_user(a.current_speaker or '')
            rec = a.known_users.setdefault(
                key, {'status': a.user_statuses.get(key, 'user'), 'relations': {}, 'aliases': []},
            )
            al = rec.setdefault('aliases', [])
            if candidate not in al and candidate.lower() != key.lower():
                al.append(candidate)
            rec['preferred_name'] = candidate
            a.save_user_statuses()

        if lang == 'ru':
            return f'Запомнил. Теперь буду звать тебя {candidate}.'
        return f'Saved. I will call you {candidate} from now on.'


    def sync_creator_identity_files(self) -> None:
        """
        statuses + persona.creator / зеркала.
        """

        a = self.a
        a.save_user_statuses()

        canonical = self.canonical_creator_name()
        aliases = list(
            dict.fromkeys(
                [canonical]
                + list(a.creator_aliases or [])
            )
        )
        pref = a.preferred_name or canonical

        store = getattr(a, 'persona_store', None)
        if store is not None:
            store.update_creator_facing(
                canonical=canonical,
                aliases=aliases,
                address_as=pref,
            )
            a.persona = store.data
            return

        if not isinstance(a.persona, dict):
            a.persona = {}
        a.persona['creator_aliases'] = aliases
        a.persona['address_creator_as'] = pref
        if not isinstance(a.persona.get('creator'), dict):
            a.persona['creator'] = {}
        a.persona['creator']['canonical_name'] = canonical
        a.persona['creator']['aliases'] = aliases
        a.persona['creator']['address_as'] = pref
        try:
            import json
            import os
            os.makedirs('data', exist_ok=True)
            with open('data/persona.json', 'w', encoding='utf-8') as f:
                json.dump(a.persona, f, ensure_ascii=False, indent=2)
        except OSError as e:
            error_logger.error(f'Ошибка сохранения persona: {e}')
