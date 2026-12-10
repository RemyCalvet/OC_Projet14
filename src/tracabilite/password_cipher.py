"""Chiffrement des contenus à partir d'un mot de passe libre."""

import base64
import hashlib
import secrets

from cryptography.fernet import Fernet, InvalidToken


class PasswordCipher:
    """Dériver automatiquement la clé avec un sel aléatoire par contenu."""

    def __init__(self, password: str):
        self.password = password.encode("utf-8")

    def _cipher(self, salt: bytes) -> Fernet:
        key = hashlib.pbkdf2_hmac("sha256", self.password, salt, 600_000, dklen=32)

        return Fernet(base64.urlsafe_b64encode(key))

    def encrypt(self, text: str) -> str:
        """Conserver le sel avec le contenu chiffré, jamais le mot de passe."""

        salt = secrets.token_bytes(16)

        # Chiffrer le texte pour en limiter la lecture aux personnes autorisées.
        encrypted = self._cipher(salt).encrypt(text.encode("utf-8")).decode("ascii")

        return salt.hex() + ":" + encrypted

    def decrypt(self, encrypted: str) -> str:
        """Retrouver le texte avec le même mot de passe après redémarrage."""

        try:
            salt_hex, token = encrypted.split(":", 1)
            salt = bytes.fromhex(salt_hex)

            if len(salt) != 16:
                raise ValueError("Sel invalide.")

            # Déchiffrer le contenu avec la clé fournie.
            return self._cipher(salt).decrypt(token.encode("ascii")).decode("utf-8")
        except (ValueError, UnicodeError) as error:
            raise InvalidToken from error
