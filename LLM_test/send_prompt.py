# [SIBGRAPI-2026 - ASCII Art NSFW]

# This script send's prompts for a LLM model (ChatGPT and Gemini) to classify the ASCII
# arts into 2 categories: "NSFW" and "SFW"
# The results are saved in the "LLM_labelled_data.csv" file, which will be used to train a classifier model in the future.
# The prompt is the following in prompt.txt file

import csv
import os
import time
import openai
from google import genai
from google.genai import errors as genai_errors
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Paths
base_data_path = "data/"
csv_input_path = os.path.join(base_data_path, "ascii_art_dataset.csv")

# Conta total de artes pelo id da última instância
with open(csv_input_path, newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    last_row = None
    for last_row in reader:
        pass
    TOTAL_ARTS = int(last_row["id"]) + 1  # +1 porque começa em 0
print(f"Total de artes encontradas: {TOTAL_ARTS:,}")

# Clientes
openai_client = None
gemini_client = None

if os.getenv("OPENAI_API_KEY"):
    openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

if os.getenv("GEMINI_API_KEY"):
    gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Limites do gemini-3.1-flash-lite
GEMINI_FREE_REQUESTS_PER_DAY = 20
GEMINI_FREE_TOKENS_PER_MIN   = 250_000
SAFETY_MARGIN                = 0.90

# Contadores
total_tokens_used    = 0
total_requests_today = 0


def parse_label(response: str, art_id: int) -> str:
    response_clean = response.strip()

    if response_clean in ("0", "1"):
        return response_clean

    tqdm.write(f"ERRO: resposta inesperada na art id {art_id}: '{response_clean}' -> fallback para -1")
    return "-1"


def make_request(prompt: str, which: str, art_id: int, retries: int = 5) -> tuple[str, int]:
    for attempt in range(retries):
        try:
            if which == "chatgpt":
                if openai_client is None:
                    raise ValueError("OPENAI_API_KEY não configurada no .env")
                response = openai_client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}]
                )
                label  = parse_label(response.choices[0].message.content, art_id)
                tokens = response.usage.total_tokens
                return label, tokens

            elif which == "gemini":
                if gemini_client is None:
                    raise ValueError("GEMINI_API_KEY não configurada no .env")
                response = gemini_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt
                )
                label  = parse_label(response.text, art_id)
                tokens = response.usage_metadata.total_token_count
                return label, tokens

            else:
                raise ValueError("Use 'chatgpt' ou 'gemini'.")

        except genai_errors.ClientError as e:
            if "429" in str(e):
                wait = 60 * (attempt + 1)
                tqdm.write(f"Rate limit (429). Aguardando {wait}s... (tentativa {attempt + 1}/{retries})")
                time.sleep(wait)
            else:
                raise

        except genai_errors.ServerError as e:
            if "503" in str(e):
                wait = 30 * (attempt + 1)
                tqdm.write(f"Servidor sobrecarregado (503). Aguardando {wait}s... (tentativa {attempt + 1}/{retries})")
                time.sleep(wait)
            else:
                raise

    raise RuntimeError(f"Falhou após {retries} tentativas.")


def check_limits(which: str) -> bool:
    if which == "gemini":
        if total_requests_today >= GEMINI_FREE_REQUESTS_PER_DAY * SAFETY_MARGIN:
            tqdm.write(f"\nATENÇÃO: limite de requisições atingido ({total_requests_today}/{GEMINI_FREE_REQUESTS_PER_DAY})")
            return False
        if total_tokens_used >= GEMINI_FREE_TOKENS_PER_MIN * SAFETY_MARGIN:
            tqdm.write(f"\nATENÇÃO: limite de tokens atingido ({total_tokens_used:,}/{GEMINI_FREE_TOKENS_PER_MIN:,})")
            return False
    return True


def get_prompt(path: str, art_id: int, csv_path: str = csv_input_path) -> str:
    """Carrega o template do prompt e substitui [ASCII_ART] pela arte do id fornecido."""
    with open(path, "r", encoding="utf-8") as f:
        prompt = f.read()

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        ascii_art = None
        for row in reader:
            if row.get("id") is not None and int(row["id"]) == art_id:
                ascii_art = row.get("texto", "")
                break

    if ascii_art is None:
        raise ValueError(f"ASCII art com id {art_id} não encontrada em {csv_path}.")
    if "[ASCII_ART]" not in prompt:
        raise ValueError("O prompt deve conter o placeholder [ASCII_ART].")

    return prompt.replace("[ASCII_ART]", ascii_art)


if __name__ == "__main__":

    MODE        = "gemini"   # "gemini", "chatgpt" ou "both"
    DELAY       = 5          # segundos entre requisições

    prompt_path = "prompt.txt"
    output_csv  = "LLM_labelled_data.csv"

    fieldnames = ["id"]
    if MODE in ("chatgpt", "both"):
        fieldnames.append("label_chatgpt")
    if MODE in ("gemini", "both"):
        fieldnames.append("label_gemini")

    with open(output_csv, "w", newline="", encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()

        pbar = tqdm(
            range(TOTAL_ARTS),
            desc="Processando artes",
            unit="art",
            colour="green"
        )

        for art_id in pbar:
            if not check_limits(MODE):
                tqdm.write(f"\nParando no id {art_id}. Retome amanhã a partir deste id.")
                break

            prompt = get_prompt(prompt_path, art_id)
            row    = {"id": art_id}
            label  = ""

            if MODE in ("chatgpt", "both"):
                label, tokens         = make_request(prompt, "chatgpt", art_id)
                row["label_chatgpt"]  = label
                total_tokens_used    += tokens
                total_requests_today += 1

            if MODE in ("gemini", "both"):
                label, tokens        = make_request(prompt, "gemini", art_id)
                row["label_gemini"]  = label
                total_tokens_used    += tokens
                total_requests_today += 1

            writer.writerow(row)
            f_out.flush()

            pbar.set_postfix({
                "reqs"  : f"{total_requests_today}/{GEMINI_FREE_REQUESTS_PER_DAY}",
                "tokens": f"{total_tokens_used:,}/{int(GEMINI_FREE_TOKENS_PER_MIN * SAFETY_MARGIN):,}",
                "label" : label
            })

            time.sleep(DELAY)