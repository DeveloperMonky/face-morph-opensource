import configparser
import re
from pathlib import Path
from typing import Dict


_PLACEHOLDER = re.compile(r"\{(\w+)\}")


class IniTranslator:
    """Loads INI translation files where [Section] is the category and values are quoted."""

    LOCALE_FILES: Dict[str, str] = {
        "en": "lang/locales_en.ini",
        "es": "lang/locales_es.ini",
        "pt_br": "lang/locales_pt_br.ini",
    }

    def __init__(self, base_dir: Path, lang: str = "en"):
        self.base_dir = base_dir
        self.lang = lang if lang in self.LOCALE_FILES else "en"
        self.data: Dict[str, Dict[str, str]] = {}
        self.load_language(self.lang)

    @staticmethod
    def _unquote(raw: str) -> str:
        s = raw.strip()
        if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
            return s[1:-1]
        if len(s) >= 2 and s.startswith("'") and s.endswith("'"):
            return s[1:-1]
        return s

    def load_language(self, lang: str) -> None:
        target_lang = lang if lang in self.LOCALE_FILES else "en"
        ini_path = self.base_dir / self.LOCALE_FILES[target_lang]
        parser = configparser.ConfigParser(interpolation=None)
        parser.optionxform = str  # preserve exact key case
        parser.read(ini_path, encoding="utf-8")

        parsed: Dict[str, Dict[str, str]] = {}
        for section in parser.sections():
            parsed[section] = {}
            for key, value in parser.items(section):
                parsed[section][key] = self._unquote(value)

        self.lang = target_lang
        self.data = parsed

    def t(self, category: str, key: str, **kwargs) -> str:
        text = self.data.get(category, {}).get(key, f"[{category}.{key}]")
        if kwargs:
            # Plain {name} substitution only: str.format() would allow attribute/index lookups
            # ({filename.__class__...}) if a locale file or a value were ever attacker-controlled.
            return _PLACEHOLDER.sub(
                lambda m: str(kwargs[m.group(1)]) if m.group(1) in kwargs else m.group(0), text
            )
        return text
