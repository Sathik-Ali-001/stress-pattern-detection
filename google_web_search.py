import requests
from bs4 import BeautifulSoup

API_KEY = ""
CSE_ID = ""

def google_search(query, api_key, cse_id, num_results=3):
    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        'key': api_key,
        'cx': cse_id,
        'q': query,
        'num': num_results
    }
    response = requests.get(url, params=params)
    if response.status_code != 200:
        print("❌ Error:", response.json())
        return []
    items = response.json().get("items", [])
    return [(item["title"], item["link"]) for item in items]

def extract_remedy_content(url):
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        res = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(res.text, 'html.parser')
        paragraphs = soup.find_all('p')

        full_text = "\n".join(
            [p.get_text().strip() for p in paragraphs if len(p.get_text().strip()) > 50]
        )

        remedy_keywords = [
            "cope", "relief", "therapy", "treatment", "manage",
            "tips", "steps", "remedy", "strategy", "deal with", "counseling"
        ]
        lines = full_text.split('.')
        remedy_lines = [
            line.strip() for line in lines if any(word in line.lower() for word in remedy_keywords)
        ]

        return ". ".join(remedy_lines[:6]) + "." if remedy_lines else "Remedy content could not be extracted."

    except Exception as e:
        return f"⚠️ Error fetching content: {e}"

def search_remedy_from_code(stress_code):
    query = f"{stress_code} stress therapy or treatment site:mayoclinic.org OR site:nhs.uk OR site:apa.org"
    results = google_search(query, API_KEY, CSE_ID, num_results=3)

    if not results:
        print("❌ No remedies found for the given code.")
        return

    print("\n🧘 Remedies for Your Stress Code:\n")
    for idx, (title, url) in enumerate(results, 1):
        print(f"{idx}. {title}")
        print(f"🔗 {url}")
        print("📝 Remedy Summary:")
        summary = extract_remedy_content(url)
        print(summary[:1000]) 
        print("-" * 80)

