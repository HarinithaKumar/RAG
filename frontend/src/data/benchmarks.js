export const LANGUAGES = [
  { code: "auto", label: "Auto-Detect (TF-IDF)" },
  { code: "hi", label: "हिन्दी (hi)" },
  { code: "bn", label: "বাংলা (bn)" },
  { code: "ta", label: "தமிழ் (ta)" },
  { code: "te", label: "తెలుగు (te)" },
  { code: "mr", label: "मराठी (mr)" },
  { code: "gu", label: "ગુજરાતી (gu)" },
  { code: "kn", label: "ಕನ್ನಡ (kn)" },
  { code: "ml", label: "മലയാളം (ml)" },
  { code: "or", label: "ଓଡ଼ିଆ (or)" },
  { code: "pa", label: "ਪੰਜਾਬੀ (pa)" },
  { code: "as", label: "অসমীয়া (as)" },
];

export const SAMPLES = [
  {
    lang: "ml",
    label: "Malayalam",
    question: "മുഗൾ സാമ്രാജ്യത്തിലെ അവസാനത്തെ ശക്തനായ ഭരണാധികാരി ആരായിരുന്നു?",
    answer: "ഔറംഗസേബ്",
    passage:
      "മുഗൾ സാമ്രാജ്യത്തിന്റെ ചരിത്രത്തിൽ ഔറംഗസേബ് ഒരു നിർണായക സ്ഥാനം വഹിക്കുന്നു. 1658 മുതൽ 1707 വരെ ഭരിച്ച ഔറംഗസേബ് മുഗൾ സാമ്രാജ്യത്തിലെ അവസാനത്തെ ശക്തനായ ഭരണാധികാരിയായി കണക്കാക്കപ്പെടുന്നു.",
    readerScore: 0.91,
    bgeScore: 0.96,
  },
  {
    lang: "hi",
    label: "Hindi",
    question: "भारत का संविधान कब लागू हुआ था?",
    answer: "26 जनवरी 1950",
    passage:
      "भारतीय संविधान सभा ने 26 नवंबर 1949 को संविधान को अपनाया था, और इसे 26 जनवरी 1950 को पूरे देश में लागू किया गया, जिसे गणतंत्र दिवस के रूप में मनाया जाता है।",
    readerScore: 0.94,
    bgeScore: 0.97,
  },
  {
    lang: "ta",
    label: "Tamil",
    question: "சங்க இலக்கியத்தில் எத்தனை திணைகள் உள்ளன?",
    answer: "ஐந்து",
    passage:
      "பழந்தமிழ் சங்க இலக்கியத்தில் அகப்பொருள் பாடல்கள் குறிஞ்சி, முல்லை, மருதம், நெய்தல், பாலை என ஐந்து திணைகளாகப் பிரிக்கப்பட்டுள்ளன.",
    readerScore: 0.89,
    bgeScore: 0.93,
  },
  {
    lang: "bn",
    label: "Bengali",
    question: "গীতাঞ্জলি কাব্যগ্রন্থের রচয়িতা কে?",
    answer: "রবীন্দ্রনাথ ঠাকুর",
    passage:
      "রবীন্দ্রনাথ ঠাকুর রচিত গীতাঞ্জলি কাব্যগ্রন্থটি ১৯১০ সালে প্রকাশিত হয় এবং এর ইংরেজি অনুবাদের জন্য তিনি ১৯১৩ সালে সাহিত্যে নোবেল পুরস্কার লাভ করেন।",
    readerScore: 0.95,
    bgeScore: 0.98,
  },
  {
    lang: "pa",
    label: "Punjabi",
    question: "ਭਾਰਤ ਦੀ ਰਾਜਧਾਨੀ ਕਿਹੜੀ ਹੈ?",
    answer: "ਨਵੀਂ ਦਿੱਲੀ",
    passage:
      "ਨਵੀਂ ਦਿੱਲੀ ਭਾਰਤ ਦੀ ਰਾਜਧਾਨੀ ਹੈ ਅਤੇ ਇਹ ਦੇਸ਼ ਦੇ ਉੱਤਰੀ ਹਿੱਸੇ ਵਿੱਚ ਸਥਿਤ ਹੈ। 1911 ਵਿੱਚ ਕੋਲਕਾਤਾ ਤੋਂ ਦਿੱਲੀ ਰਾਜਧਾਨੀ ਤਬਦੀਲ ਕੀਤੀ ਗਈ ਸੀ।",
    readerScore: 0.92,
    bgeScore: 0.95,
  },
];

export const SYSTEM_RESULTS = [
  { name: "BM25 + Reader", hit1: "49.3", hit3: "65.0", hit5: "70.5", hit10: "77.5", mrr: "0.59", em: "33.0", f1: "41.66" },
  { name: "Dense (mE5) + Reader", hit1: "62.9", hit3: "80.0", hit5: "84.9", hit10: "90.4", mrr: "0.72", em: "39.4", f1: "50.90" },
  { name: "Hybrid (RRF) + Reader", hit1: "62.6", hit3: "78.2", hit5: "83.2", hit10: "92.1", mrr: "0.72", em: "40.2", f1: "51.40" },
  { name: "Hybrid + Rerank + Reader (Proposed)", hit1: "85.6", hit3: "92.2", hit5: "94.1", hit10: "96.0", mrr: "0.89", em: "51.1", f1: "64.84", highlight: true },
  { name: "Oracle Passage + Reader (Upper Bound)", hit1: "100.0", hit3: "100.0", hit5: "100.0", hit10: "100.0", mrr: "1.00", em: "56.4", f1: "71.64", muted: true },
];

export const LANG_BENCHMARKS = [
  { code: "gu", name: "Gujarati", family: "indo", f1: 79.46 },
  { code: "hi", name: "Hindi", family: "indo", f1: 76.77 },
  { code: "mr", name: "Marathi", family: "indo", f1: 73.16 },
  { code: "bn", name: "Bengali", family: "indo", f1: 66.87 },
  { code: "as", name: "Assamese", family: "indo", f1: 64.62 },
  { code: "kn", name: "Kannada", family: "drav", f1: 64.28 },
  { code: "ml", name: "Malayalam", family: "drav", f1: 63.88 },
  { code: "te", name: "Telugu", family: "drav", f1: 59.60 },
  { code: "ta", name: "Tamil", family: "drav", f1: 58.34 },
  { code: "or", name: "Odia", family: "indo", f1: 57.94 },
  { code: "pa", name: "Punjabi", family: "indo", f1: 55.32 },
];
