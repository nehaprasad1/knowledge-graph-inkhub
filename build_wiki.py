"""Build wiki.csv from terms_batch_*.txt in order (pandas-free, stdlib only)."""
import os, re, glob, csv

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "wiki.csv")

JUNK_EXACT = {
    "b1g1", "b1g1 free", "bogo", "sale", "new", "new arrivals", "trending",
    "trending this week", "top selling", "best selling", "best selling 2026",
    "best sellers 2026", "buy 1 get 1 free", "buy 2 get 1 free", "new offer",
    "on sale", "new tatts", "newly added", "recently added", "all",
    "all designs", "all collections", "products above 500", "products below 499",
    "products above", "products below", "new mens collection", "new men's collection",
    "h1-200", "high vibes ink", "high in the bible", "pack", "packs", "offer pack deals",
}
JUNK_PREFIX = ("products above", "products below", "new ", "top ", "best ", "buy ", "high ")

SIZE_RE = re.compile(r"(\d+(\.\d+)?\s*inch|\bxxl\b|\bxl\b|\bextra small\b|\bextra large\b|\bsmall\b|\bmedium\b|\blarge\b|\bmini\b|\bmicro\b|\bxxxl\b)", re.I)
PLACEMENT = {"arm", "forearm", "chest", "back", "neck", "wrist", "shoulder", "bicep", "biceps", "calf", "thigh", "ankle", "ankles", "hand", "finger", "fingers", "rib cage", "ribcage", "collar bone", "collarbone", "navel", "hip", "waist", "spine", "chest and shoulder", "full arm", "full body", "side arm", "forearm 1", "backhand", "forehand", "fore head", "forehead", "thighs", "calf", "bicep", "armpit", "elbow", "knee", "leg", "foot", "toe", "ear", "behind ear", "face", "cheek", "lip", "tongue", "stomach", "belly", "side", "ribs", "shoulder blade", "collar", "nape", "temple"}
AUDIENCE = {"men", "women", "couple", "unisex", "for him", "for her", "men s collection", "mens", "womens", "kids", "girls", "boys", "bride", "groom", "mom", "dad", "family", "friends", "best friends", "sister", "brother"}
STYLE = {"geometric", "minimal", "minimalist", "minimalistic", "tribal", "line art", "lineart", "fine line", "realistic", "hyper realistic", "abstract", "watercolor", "water colour", "blackwork", "dotwork", "sketch", "mandala", "pattern", "patterns", "symmetry", "symmetrical", "asymmetry", "optical illusion", "illusion", "3d", "realism", "surreal", "surrealism", "vintage", "retro", "grunge", "graffiti", "pop art", "cartoon", "anime", "comic", "illustration", "artistic", "art", "calligraphy", "typography", "lettering", "handwriting", "script", "gothic font", "old school", "new school", "japanese", "chinese", "indian traditional"}
MOOD = {"dark", "cute", "funny", "fun", "aesthetic", "vintage", "gothic", "edgy", "bold", "delicate", "dainty", "elegant", "classy", "sassy", "savage", "cool", "awesome", "beautiful", "pretty", "hot", "sexy", "romantic", "emotional", "sad", "happy", "positive", "motivational", "inspirational", "spiritual", "mystical", "magical", "dreamy", "ethereal", "celestial", "cosmic", "divine", "holy", "sacred", "peaceful", "calm", "serene", "wild", "fierce", "fearless", "brave", "strong", "powerful", "rebel", "rebellious", "badass", "attitude", "swag"}
THEME_WORDS = {"spiritual", "nature", "animal", "celestial", "love", "words", "dark", "fantasy", "pop culture", "music", "sports", "travel", "ocean", "mountain", "flower", "art"}

THEME_MAP = [
    ("spiritual", {"om", "mahadev", "shiva", "shiv", "hanuman", "bajrangbali", "buddha", "guru", "mantra", "mandala", "lotus", "yoga", "meditation", "karma", "dharma", "moksha", "shlok", "sanskrit", "vedic", "hindu", "god", "goddess", "divine", "holy", "sacred", "temple", "prayer", "faith", "soul", "spirit", "spiritual", "religious", "religion", "blessing", "blessed", "god is great", "mahakaal", "kaal", "rudra", "krishna", "radha", "ram", "ganesh", "ganesha", "sai", "sai baba", "jesus", "cross", "church", "bible", "allah", "islamic", "quran", "waheguru", "khalsa", "satnam", "ek onkar", "guru nanak", "church", "angel", "demon", "devil", "evil eye", "hamsa", "hamsa hand", "third eye", "chakra", "chakras", "aura", "energy", "healing", "protection", "meditate"}),
    ("celestial", {"moon", "sun", "stars", "star", "zodiac", "astrology", "constellation", "galaxy", "universe", "planet", "saturn", "cosmos", "cosmic", "lunar", "solar", "eclipse", "comet", "meteor", "nebula", "sky", "cloud", "clouds", "rain", "rainbow", "thunder", "lightning", "celestial", "astronomy", "horoscope", "aries", "taurus", "gemini", "cancer", "leo", "virgo", "libra", "scorpio", "sagittarius", "capricorn", "aquarius", "pisces"}),
    ("animal", {"tiger", "lion", "wolf", "wolves", "eagle", "bird", "birds", "butterfly", "butterflies", "butterfly tattoo", "cat", "dog", "snake", "dragon", "fish", "koi", "koi fish", "shark", "whale", "dolphin", "octopus", "spider", "scorpion", "bee", "bees", "honeybee", "ant", "elephant", "horse", "deer", "fox", "bear", "panda", "rabbit", "bunny", "owl", "crow", "raven", "parrot", "peacock", "feather", "feathers", "wings", "paw", "paws", "paw print", "animal", "animals", "wild", "wildlife", "jungle", "safari", "pet", "insect", "insects", "beetle", "moth", "frog", "turtle", "tortoise", "crab", "lobster", "jellyfish", "seahorse", "stingray", "shark", "cheetah", "leopard", "panther", "jaguar", "cougar", "hyena", "gorilla", "monkey", "ape", "kangaroo", "koala", "sloth", "hedgehog", "squirrel", "mouse", "rat", "bat", "swan", "duck", "goose", "flamingo", "stork", "heron", "crane", "dove", "pigeon", "sparrow", "hawk", "falcon", "vulture", "ostrich", "emu", "penguin", "rooster", "hen", "chicken", "turkey", "lizard", "gecko", "chameleon", "crocodile", "alligator", "dinosaur", "trex", "mammoth", "unicorn", "phoenix", "griffin", "mermaid", "kraken", "yeti", "bigfoot"}),
    ("nature", {"flower", "flowers", "floral", "rose", "roses", "lotus", "lily", "lilies", "sunflower", "daisy", "daisies", "tulip", "orchid", "hibiscus", "jasmine", "marigold", "lavender", "leaf", "leaves", "tree", "trees", "forest", "jungle", "mountain", "mountains", "ocean", "sea", "wave", "waves", "water", "river", "lake", "waterfall", "beach", "island", "desert", "cactus", "palm", "palm tree", "bamboo", "mushroom", "mushrooms", "vine", "vines", "ivy", "fern", "grass", "meadow", "garden", "botanical", "herb", "herbs", "plant", "plants", "seed", "seeds", "sprout", "bloom", "blossom", "petal", "petals", "branch", "branches", "root", "roots", "earth", "nature", "natural", "environment", "landscape", "sunset", "sunrise", "season", "spring", "summer", "autumn", "fall", "winter", "snow", "snowflake", "ice", "fire", "flame", "flames", "stone", "rock", "crystal", "gem", "diamond", "pearl"}),
    ("love", {"love", "heart", "hearts", "romance", "romantic", "couple", "couples", "wedding", "marriage", "bride", "groom", "valentine", "kiss", "hug", "affection", "amour", "beloved", "sweetheart", "darling", "promise", "forever", "together", "soulmate", "twin flame", "cupid", "arrow", "lock", "key", "locket", "ring", "rings", "infinity", "eternity", "devotion", "loyalty", "trust", "care", "family", "mom", "dad", "mama", "papa", "mother", "father", "sister", "brother", "friendship", "friends", "best friends", "bff"}),
    ("words", {"quote", "quotes", "text", "word", "words", "typography", "lettering", "script", "font", "calligraphy", "numbers", "numerals", "numerical", "one word", "single word", "single-word", "name", "names", "initial", "initials", "date", "dates", "year", "lyrics", "song lyrics", "poem", "poetry", "shayari", "saying", "sayings", "proverb", "mantra", "slogan", "motto", "affirmation", "manifest", "manifestation", "111", "1111", "11 11", "angel numbers", "angel number", "444", "777", "333", "888", "999", "222", "555", "111", "222", "123", "1234", "est", "est 1998", "birthday", "anniversary", "zodiac sign", "roman numerals", "binary", "code", "coordinates", "latitude", "longitude"}),
    ("dark", {"dark", "skull", "skulls", "skeleton", "death", "dead", "ghost", "ghosts", "demon", "demons", "devil", "satan", "hell", "horror", "scary", "creepy", "spooky", "gore", "blood", "bloody", "knife", "knives", "dagger", "sword", "swords", "gun", "guns", "bullet", "bullets", "poison", "venom", "spider web", "cobweb", "bat", "bats", "crow", "raven", "black cat", "witch", "witchcraft", "ouija", "pentagram", " upside down cross", "reaper", "grim reaper", "zombie", "vampire", "werewolf", "mummy", "curse", "cursed", "nightmare", "dark aesthetic", "dark tattoo", "dark vibe", "edgy", "goth", "gothic", "emo", "punk", "grunge", "metal", "rock", "hardcore"}),
    ("fantasy", {"dragon", "dragons", "fairy", "fairies", "angel", "angels", "demon", "dwarf", "elf", "elves", "wizard", "witch", "mage", "sorcerer", "magic", "magical", "spell", "enchanted", "enchantment", "fantasy", "myth", "mythology", "mythical", "legend", "legendary", "epic", "hero", "heroine", "warrior", "knight", "samurai", "ninja", "viking", "pirate", "mermaid", "unicorn", "phoenix", "griffin", "pegasus", "centaur", "minotaur", "hydra", "kraken", "yeti", "cyclops", "medusa", "zeus", "poseidon", "hades", "athena", "ares", "apollo", "artemis", "hermes", "odin", "thor", "loki", "freya", "valhalla", "excalibur", "hogwarts", "harry potter", "lord of the rings", "game of thrones", "star wars", "marvel", "dc", "superhero", "batman", "superman", "spiderman", "wonder woman", "iron man", "captain america", "thor", "hulk", "avengers", "justice league", "pokemon", "pikachu", "naruto", "goku", "luffy", "anime", "manga", "studio ghibli", "totoro"}),
    ("pop culture", {"bts", "bts army", "kpop", "k-pop", "blackpink", "taylor swift", "taylor", "swift", "ariana grande", "billie eilish", "harry styles", "one direction", "justin bieber", "selena gomez", "cricket", "virat kohli", "dhoni", "ipl", "football", "messi", "ronaldo", "neymar", "nba", "lebron", "kobe", "nfl", "f1", "formula 1", "pubg", "bgmi", "free fire", "gta", "minecraft", "fortnite", "among us", "netflix", "stranger things", "squid game", "money heist", "breaking bad", "friends", "the office", "marvel", "avengers", "spiderman", "batman", "disney", "mickey mouse", "minnie mouse", "donald duck", "tom and jerry", "shinchan", "doraemon", "pokemon", "pikachu", "naruto", "one piece", "dragon ball", "attack on titan", "demon slayer", "jujutsu kaisen", "tokyo revengers", "death note", "my hero academia", "haikyuu", "kuroko", "slam dunk", "captain tsubasa", "doraemon", "shinchan", "chhota bheem", "motu patlu"}),
]

HINDI = {
    "om": "om|ॐ", "mahadev": "mahadev|महादेव|shiv|शिव", "shiv": "shiv|शिव", "shiva": "shiv|शिव",
    "hanuman": "hanuman|हनुमान|bajrangbali|बजरंगबली", "bajrangbali": "bajrangbali|बजरंगबली",
    "krishna": "krishna|कृष्णा|kanha|कान्हा", "radha": "radha|राधा", "ram": "ram|राम|siya ram|सिया राम",
    "ganesh": "ganesh|गणेश|ganpati|गणपति", "ganesha": "ganesh|गणेश", "saraswati": "saraswati|सरस्वती",
    "lakshmi": "lakshmi|लक्ष्मी", "durga": "durga|दुर्गा|maa durga|माँ दुर्गा", "kali": "kali|काली|maa kali|माँ काली",
    "buddha": "buddha|बुद्ध", "karma": "karma|कर्म", "dharma": "dharma|धर्म", "moksha": "moksha|मोक्ष",
    "yoga": "yoga|योग", "mandala": "mandala|मंडल", "lotus": "kamal|कमल", "namaste": "namaste|नमस्ते",
    "shanti": "shanti|शांति", "prem": "prem|प्रेम|pyaar|प्यार", "pyaar": "pyaar|प्यार",
    "dil": "dil|दिल", "jaan": "jaan|जान", "maa": "maa|माँ", "papa": "papa|पापा",
    "bhai": "bhai|भाई", "behen": "behen|बहन", "dost": "dost|दोस्त|yaar|यार",
    "sanskrit": "sanskrit|संस्कृत", "shlok": "shlok|श्लोक", "mantra": "mantra|मंत्र",
    "sher": "sher|शेर", "tiger": "tiger|बाघ|bagh|बाघ", "lion": "sher|शेर",
    "mor": "mor|मोर|peacock|मोर", "peacock": "mor|मोर", "chand": "chand|चाँद|moon|चंद्रमा",
    "moon": "chand|चाँद", "suraj": "suraj|सूरज|sun|सूर्य", "sun": "suraj|सूरज",
    "tara": "tara|तारा|stars|तारे", "phool": "phool|फूल|flower|फूल", "gulab": "gulab|गुलाब|rose|गुलाब",
    "dil se": "dil se|दिल से",
}

SYNONYMS = {
    "bicep": "biceps", "biceps": "bicep", "ankle": "ankles", "ankles": "ankle",
    "wrist": "wrists", "rose": "roses|gulab", "roses": "rose|gulab",
    "butterfly": "butterflies", "butterflies": "butterfly",
    "eye": "eyes", "eyes": "eye", "wing": "wings", "wings": "wing",
    "feather": "feathers", "feathers": "feather", "flower": "flowers|floral",
    "flowers": "flower|floral", "floral": "flowers|flower",
    "fineline": "fine line", "fine line": "fineline",
    "lineart": "line art", "line art": "lineart",
}

def classify(label):
    l = label.lower().strip()
    if l in JUNK_EXACT or l.startswith(JUNK_PREFIX):
        return "junk", ""
    if re.fullmatch(r"[\d\s\-/xX]+", l):
        return "junk", ""
    if SIZE_RE.search(l):
        return "size", ""
    if l in PLACEMENT:
        return "placement", ""
    if l in AUDIENCE:
        return "audience", ""
    # theme broad words
    if l in THEME_WORDS:
        return "theme", l
    for theme, words in THEME_MAP:
        if l in words:
            # broad single-word theme names -> type theme
            if l == theme:
                return "theme", theme
            # style/mood vocab
            if l in STYLE:
                return "style", theme
            if l in MOOD:
                return "mood", theme
            return "subject", theme
    if l in STYLE:
        return "style", ""
    if l in MOOD:
        return "mood", theme_guess(l)
    return "subject", theme_guess(l)

def theme_guess(l):
    for theme, words in THEME_MAP:
        if l in words:
            return theme
    # keyword contains
    for theme, words in THEME_MAP:
        for w in words:
            if w in l or l in w:
                return theme
    if any(k in l for k in ["tattoo", "ink"]):
        return ""
    return ""

MEANING_TPL = {
    "placement": "A placement tag showing the design is meant for the {label}.",
    "size": "A size tag indicating the design comes in {label} dimensions (about 1 inch = small, 3-4 inch = medium, 6+ inch = large).",
    "audience": "An audience tag marking designs popular with {label}.",
    "style": "A style tag for {label} artwork.",
    "mood": "A mood tag for designs with a {label} feel.",
    "theme": "A broad theme tag grouping {label} designs.",
    "subject": "A subject tag for tattoo designs featuring {label}.",
    "junk": "A shop/system tag used for offers, filters or batches — not a design description.",
}

def meaning_for(label, typ, theme, related):
    if typ == "junk":
        return "A shop or offer tag used for filtering and promotions, not describing the artwork itself."
    base = MEANING_TPL.get(typ, MEANING_TPL["subject"]).format(label=label)
    extra = ""
    if theme in ("spiritual",) :
        extra = " Often carries Hindu or Buddhist symbolism (protection, devotion, inner strength)."
    elif theme == "love":
        extra = " Often chosen for couples, anniversaries or self-love reminders."
    elif theme == "celestial":
        extra = " Often linked to zodiac signs, birth charts or manifestation beliefs."
    elif theme == "dark":
        extra = " Part of dark/gothic aesthetics; check the design is not misapplied to cute subjects."
    rel = ""
    if related:
        rel = f" Commonly paired with {', '.join(related[:3])}."
    return (base + extra + rel).strip()

def parse_terms_line(line):
    parts = [p.strip() for p in line.split(" | ")]
    if len(parts) < 4:
        return None
    label = parts[0]
    m = re.search(r"(\d+)", parts[1])
    count = int(m.group(1)) if m else 0
    ex = parts[2]
    if ex.lower().startswith("e.g."):
        ex = ex[4:].strip()
    rel = parts[3]
    if rel.lower().startswith("often with:"):
        rel = rel[len("often with:"):].strip()
    return label, count, ex, rel

def main():
    batches = sorted(glob.glob(os.path.join(BASE, "terms_batch_*.txt")))
    if not batches:
        print("No batch files found")
        return
    seen = {}
    order = []
    for bp in batches:
        with open(bp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                p = parse_terms_line(line)
                if not p:
                    continue
                lab, cnt, ex, rel = p
                if lab not in seen:
                    seen[lab] = (cnt, ex, rel)
                    order.append(lab)
    # also ensure terms_for_ai.txt coverage
    tp = os.path.join(BASE, "terms_for_ai.txt")
    if os.path.exists(tp):
        with open(tp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                p = parse_terms_line(line)
                if not p:
                    continue
                lab, cnt, ex, rel = p
                if lab not in seen:
                    seen[lab] = (cnt, ex, rel)
                    order.append(lab)
    rows = []
    for lab in order:
        cnt, ex, relstr = seen[lab]
        rels = [r.strip() for r in relstr.split(",") if r.strip()]
        rels = [r for r in rels if r in seen][:5]
        typ, theme = classify(lab)
        # same_as: curated + plural variant
        sa = set()
        if lab.lower() in SYNONYMS:
            sa.update(SYNONYMS[lab.lower()].split("|"))
        # plural/singular
        ll = lab.lower()
        if ll.endswith("s") and len(ll) > 3 and ll[:-1] in seen:
            sa.add(ll[:-1])
        cand = ll + "s"
        if cand in seen and cand != ll:
            sa.add(cand)
        # space-hyphen variant
        if "-" in lab:
            sa.add(lab.replace("-", " "))
        if " " in lab and lab.replace(" ", "-") in seen:
            sa.add(lab.replace(" ", "-"))
        same_as = "|".join(sorted(sa)) if sa else ""
        hindi = HINDI.get(ll, "")
        related = "|".join(rels[:5])
        meaning = meaning_for(lab, typ, theme, rels)
        notes = ""
        if typ == "junk":
            notes = ""
        elif cnt < 3 or len(lab) <= 2:
            notes = "unsure"
        rows.append([lab, meaning, typ, theme, same_as, hindi, related, cnt, ex, notes])
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "meaning", "type", "theme", "same_as", "hindi", "related", "count", "examples", "notes"])
        w.writerows(rows)
    print(f"labels in terms: {len(seen)}, rows in wiki.csv: {len(rows)}")
    print(f"wrote {OUT}")

if __name__ == "__main__":
    main()
