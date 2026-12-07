from __future__ import annotations

import random
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.interface.assistant import Assistant


class TeachCoach:
    """
    Режим записи знаний: явный урок, ответ на вопрос Протоса, незнакомое слово.
    """

    def __init__(self, assistant: Assistant) -> None:
        self.a = assistant

    # --- детекторы (бывшие staticmethod) ---

    @staticmethod
    def wants_to_teach(text: str) -> bool:
        t = text.lower().strip()
        t = re.sub(r'[.!?…]+$', '', t).strip()
        triggers = (
            'запомни', 'запомни это', 'выучи', 'изучи',
            'запиши', 'запиши это', 'добавь знание', 'это знание',
            'remember', 'remember this',
        )
        return any(
            t == tr or t.startswith(tr + ' ') or t.startswith(tr + ':')
            for tr in triggers
        )

    @staticmethod
    def wants_to_be_asked(text: str) -> bool:
        t = text.lower()
        triggers = [
            'задай вопрос', 'задайте вопрос', 'спроси меня', 'спросите меня',
            'давай поучимся', 'давайте поучимся', 'поучимся',
            'проверь меня', 'хочу поучиться', 'задавай вопросы',
        ]
        return any(p in t for p in triggers)

    @staticmethod
    def is_exit(text: str) -> bool:
        low = text.lower().strip()
        exits = [
            'хватит', 'достаточно', 'стоп', 'не надо', 'не нужно',
            'хватит вопросов', 'без вопросов', 'потом', 'не сейчас',
            'закончим', 'стоп учиться', 'не хочу учиться', 'отмена',
        ]
        return any(p in low for p in exits)

    @staticmethod
    def is_reject(text: str) -> bool:
        low = text.lower().strip()
        rejects = [
            'уже отвечал', 'уже отвечала', 'уже задавал', 'уже спрашивал',
            'другой вопрос', 'задавай другой', 'следующий вопрос',
            'не знаю', 'пропусти', 'не хочу отвечать',
            'этот вопрос', 'на этот вопрос',
        ]
        return any(p in low for p in rejects)

    @staticmethod
    def parse_pair(text: str) -> tuple[str, str] | None:
        m = re.search(
            r'(?:вопрос|question)\s*:\s*(.+?)\s*(?:ответ|answer)\s*:\s*(.+)',
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not m:
            return None
        q = m.group(1).strip().strip(' \n')
        a = m.group(2).strip().strip(' \n')
        if len(q) < 2 or len(a) < 2:
            return None
        return q, a

    # --- основная логика ---

    def find_unknown_word(self, text: str) -> str | None:
        a = self.a
        if not a.learning_manager or not a.text_processor.word_to_idx:
            return None
        stop = {
            'и', 'в', 'на', 'с', 'по', 'для', 'не', 'что', 'это', 'как', 'а', 'но',
            'я', 'ты', 'он', 'она', 'мы', 'вы', 'они', 'же', 'ли', 'бы', 'к', 'у',
            'из', 'о', 'об', 'от', 'до', 'за', 'при', 'или', 'да', 'нет', 'то',
            'меня', 'мне', 'тебя', 'вам', 'нас', 'их', 'его', 'её', 'ее',
        }
        tokens = re.findall(r'[а-яёa-z]{4,}', text.lower())
        vocab = a.text_processor.word_to_idx
        for w in tokens:
            if w in stop:
                continue
            if w not in vocab and w.capitalize() not in vocab:
                return w
        return None

    def make_question(self, kind: str, word: str | None = None) -> str:
        a = self.a
        a.pending_teach = {'type': kind, 'prompt': word or ''}

        if kind == 'unknown_word' and word:
            return (
                f'Я пока не уверен, что значит «{word}». '
                f'Объясни коротко своими словами?'
            )

        if kind == 'explicit_qa':
            return (
                'Пришли пару в формате:\n'
                'Вопрос: …\nОтвет: …\n'
                'Или «отмена».'
            )

        candidates = [
            'Объясни одним предложением, что такое обучение с учителем.',
            'Чем слово отличается от токена в нейросети?',
            'Зачем нужна память в диалоге?',
            'Что такое переобучение простыми словами?',
        ]

        def already_answered(question: str) -> bool:
            qn = a._normalize_question(question)
            for pair in a.qa_pairs:
                pq = a._normalize_question(pair.get('question', ''))
                ans = (pair.get('answer') or '').strip()
                if not ans or len(ans) < 15:
                    continue
                bad = ['уже отвечал', 'не знаю', 'расскажи подробнее', 'спасибо, запомнил']
                if any(b in ans.lower() for b in bad):
                    continue
                if pq == qn or a._qa_similarity(question, pair.get('question', '')) >= 0.6:
                    return True
            return False

        pool = [q for q in candidates if not already_answered(q)]
        if not pool:
            a.pending_teach = None
            return (
                'Пока нечего спрашивать — на базовые темы ответы уже есть. '
                'Можешь сам что-то объяснить, или скажи «задай вопрос» позже.'
            )
        q = random.choice(pool)
        a.pending_teach['prompt'] = q
        return f'Хорошо, давай поучимся.\n{q}'

    def start_explicit_lesson(self, user_input: str, lang: str = 'ru') -> str:
        """
        После «запомни» / «выучи».
        """

        a = self.a
        pair = self.parse_pair(user_input)
        if pair:
            q, ans = pair
            a.add_qa_pair(q, ans, source='teach')
            if a.learning_manager:
                a.learning_manager.learn_from_text(
                    f'Вопрос: {q}\nОтвет: {ans}',
                    source='teach',
                )
            a.pending_teach = None
            return f'Запомнил.\nВопрос: {q}\nОтвет: {ans}'

        a.pending_teach = {'type': 'explicit_qa', 'prompt': ''}
        if lang == 'ru':
            return (
                'Хорошо. Пришли знание в формате:\n'
                'Вопрос: …\nОтвет: …\n'
                'Или «отмена».'
            )
        return 'OK. Send:\nQuestion: …\nAnswer: …\nOr «cancel».'

    def handle_answer(self, user_input: str) -> str:
        a = self.a
        text = (user_input or '').strip()
        info = a.pending_teach or {}
        kind = info.get('type', 'user_request')
        prompt = info.get('prompt', '')

        if self.is_exit(text):
            a.pending_teach = None
            return (
                'Запись отменена. Если захочешь продолжить — '
                'скажи «запомни» или «давай поучимся».'
            )

        if a.user_role not in ('creator', 'owner'):
            a.pending_teach = None
            return (
                'Доступ запрещён.\n'
                'Записывать знания в мою базу могут только создатель или владелец.'
            )

        if kind == 'explicit_qa':
            pair = self.parse_pair(text)
            if not pair:
                return (
                    'Не разобрал пару. Формат:\n'
                    'Вопрос: …\nОтвет: …\n'
                    'Или «отмена».'
                )
            q, ans = pair
            a.pending_teach = None
            a.add_qa_pair(q, ans, source='teach')
            if a.learning_manager:
                a.learning_manager.learn_from_text(
                    f'Вопрос: {q}\nОтвет: {ans}',
                    source='teach',
                )
            return f'Запомнил.\nВопрос: {q}\nОтвет: {ans}'

        if self.is_reject(text):
            return self.make_question('user_request')

        if len(text) < 5:
            return 'Слишком короткий ответ. Чуть разверни или скажи «пропусти» / «хватит».'

        a.pending_teach = None

        if kind == 'unknown_word' and prompt:
            pair = f'Слово: {prompt}\nЗначение: {text}'
            if a.learning_manager:
                a.learning_manager.learn_from_text(pair, source='teach_dialog')
            a.add_qa_pair(f'что значит {prompt}', text, source='teach')
            return 'Запомнил значение слова.'

        if prompt:
            if a.learning_manager:
                a.learning_manager.learn_from_text(
                    f'Вопрос: {prompt}\nОтвет: {text}',
                    source='teach_dialog',
                )
            a.add_qa_pair(prompt, text, source='teach')
            return 'Спасибо, запомнил. Так я становлюсь чуть понятливее.'

        return 'Не понял, что сохранять. Скажи «запомни» и пришли пару Вопрос/Ответ.'