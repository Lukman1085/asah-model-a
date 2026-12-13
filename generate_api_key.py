"""Membuat nilai acak untuk MODEL_A_API_KEY.

Jalankan: python generate_api_key.py
Salin nilainya ke Variables Railway DAN secret Edge Function Supabase (nilainya harus sama persis).
Jangan pernah menyimpan hasilnya di repo.
"""
import secrets

if __name__ == "__main__":
    print("MODEL_A_API_KEY =", secrets.token_urlsafe(32))
