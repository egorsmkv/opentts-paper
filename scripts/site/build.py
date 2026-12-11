"""Build the OpenTTS-UK paper site (en at /; uk, de, fr, es, pt, it, pl, el, tr, ar (RTL), he (RTL), zh, hi, ja, ko under /<lang>/) into the opentts-paper repo.

Usage: python build.py <repo dir>
Reads ../paper/main.pdf, ../up/assets/figures/*.png, ../up/assets/phoneme_matrix.png,
../work/eval_mova/out/{results.json,meta.jsonl,<system>/<voice>/<id>.wav}, sample_ids.json and
sample_text.json (the stressed text of the samples, written by make_sample_text.py).
Audio samples are converted to 64 kbit/s mono MP3 with ffmpeg, again when the WAV is newer than the MP3.
"""

import html
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVAL = ROOT / 'work/eval_mova/out'
VOICES = ['kateryna', 'lada', 'mykyta', 'oleksa', 'tetiana']
SYSTEMS = [
    ('gt', 'Recording', 'Запис'),
    ('omnivoice', 'OmniVoice + LoRA', 'OmniVoice + LoRA'),
    ('holos', 'HolosTTS', 'HolosTTS'),
    ('higgs', 'Higgs Audio v3', 'Higgs Audio v3'),
    ('mova', 'mova-tts', 'mova-tts'),
    ('voxtream', 'VoXtream3', 'VoXtream3'),
    ('firered', 'FireRedTTS3', 'FireRedTTS3'),
    ('grainspeech', 'GrainSpeech*', 'GrainSpeech*'),
    ('robinhad', 'Ukrainian TTS*', 'Ukrainian TTS*'),
    ('piper', 'OpenTTS-UK Piper', 'OpenTTS-UK Piper'),
]
PV = 'https://huggingface.co/rhasspy/piper-voices/tree/main/uk/uk_UA/'
# (name, author, en, uk, [(link text, url)]); group 'eval' = evaluated in the paper, 'built' = trained on these voices
LANG_LABEL = {
    'en': 'Language',
    'uk': 'Мова',
    'de': 'Sprache',
    'fr': 'Langue',
    'es': 'Idioma',
    'pt': 'Idioma',
    'it': 'Lingua',
    'pl': 'Język',
    'el': 'Γλώσσα',
    'tr': 'Dil',
    'ar': 'اللغة',
    'he': 'שפה',
    'zh': '语言',
    'hi': 'भाषा',
    'ja': '言語',
    'ko': '언어',
}
LANGS = [
    ('en', 'English', ''),
    ('uk', 'Українська', 'uk/'),
    ('de', 'Deutsch', 'de/'),
    ('fr', 'Français', 'fr/'),
    ('es', 'Español', 'es/'),
    ('pt', 'Português', 'pt/'),
    ('it', 'Italiano', 'it/'),
    ('pl', 'Polski', 'pl/'),
    ('el', 'Ελληνικά', 'el/'),
    ('tr', 'Türkçe', 'tr/'),
    ('ar', 'العربية', 'ar/'),
    ('he', 'עברית', 'he/'),
    ('zh', '中文', 'zh/'),
    ('hi', 'हिन्दी', 'hi/'),
    ('ja', '日本語', 'ja/'),
    ('ko', '한국어', 'ko/'),
]
LOCALE = {
    'en': 'en_US',
    'uk': 'uk_UA',
    'de': 'de_DE',
    'fr': 'fr_FR',
    'es': 'es_ES',
    'pt': 'pt_PT',
    'it': 'it_IT',
    'pl': 'pl_PL',
    'el': 'el_GR',
    'tr': 'tr_TR',
    'ar': 'ar_AR',
    'he': 'he_IL',
    'zh': 'zh_CN',
    'hi': 'hi_IN',
    'ja': 'ja_JP',
    'ko': 'ko_KR',
}
DIR = {'ar': 'rtl', 'he': 'rtl'}
REC = {
    'en': 'Recording',
    'uk': 'Запис',
    'de': 'Aufnahme',
    'fr': 'Enregistrement',
    'es': 'Grabación',
    'pt': 'Gravação',
    'it': 'Registrazione',
    'pl': 'Nagranie',
    'el': 'Ηχογράφηση',
    'tr': 'Kayıt',
    'ar': 'التسجيل',
    'he': 'הקלטה',
    'zh': '原始录音',
    'hi': 'रिकॉर्डिंग',
    'ja': '元の録音',
    'ko': '원본 녹음',
}
# block heading of the results table for the baseline trained for the paper (it did not see the test sentences)
B_BASE = {
    'en': 'Trained on the training split (test sentences not seen)',
    'uk': 'Навчена на навчальній вибірці (тестових речень не бачила)',
    'de': 'Auf dem Trainingssplit trainiert (Testsätze nicht gesehen)',
    'fr': 'Entraîné sur la partition d’entraînement (phrases de test non vues)',
    'es': 'Entrenado con la partición de entrenamiento (oraciones de prueba no vistas)',
    'pt': 'Treinado com a partição de treino (frases de teste não vistas)',
    'it': 'Addestrato sulla partizione di addestramento (frasi di test non viste)',
    'pl': 'Wytrenowany na zbiorze treningowym (zdania testowe nieznane)',
    'el': 'Εκπαιδευμένο στο υποσύνολο εκπαίδευσης (δεν έχει δει τις προτάσεις ελέγχου)',
    'tr': 'Eğitim bölümüyle eğitilen (test cümlelerini görmemiş)',
    'ar': 'مدرَّب على قسم التدريب (لم يرَ جمل الاختبار)',
    'he': 'אומן על חלוקת האימון (לא ראה את משפטי המבחן)',
    'zh': '在训练集上训练（未见过测试句）',
    'hi': 'प्रशिक्षण विभाजन पर प्रशिक्षित (टेस्ट वाक्य नहीं देखे)',
    'ja': '学習用分割で学習（テスト文は未学習）',
    'ko': '학습 분할로 학습 (테스트 문장 미학습)',
}
PIPER_DESC = {
    'de': 'Baseline des Artikels: ein Mehrsprechermodell Piper (VITS) mit allen fünf Stimmen, nur auf dem Trainingssplit trainiert; läuft auf der CPU (CC BY-NC 4.0).',
    'fr': 'Modèle de référence de l’article : un modèle Piper (VITS) multi-locuteurs avec les cinq voix, entraîné uniquement sur la partition d’entraînement ; fonctionne sur CPU (CC BY-NC 4.0).',
    'es': 'Modelo de referencia del artículo: un modelo Piper (VITS) multilocutor con las cinco voces, entrenado solo con la partición de entrenamiento; funciona en CPU (CC BY-NC 4.0).',
    'pt': 'Modelo de referência do artigo: um modelo Piper (VITS) multilocutor com as cinco vozes, treinado apenas com a partição de treino; funciona em CPU (CC BY-NC 4.0).',
    'it': 'Modello di riferimento dell’articolo: un modello Piper (VITS) multi-speaker con tutte e cinque le voci, addestrato solo sulla partizione di addestramento; funziona su CPU (CC BY-NC 4.0).',
    'pl': 'Model bazowy z artykułu: jeden model Piper (VITS) z wieloma mówcami, ze wszystkimi pięcioma głosami, wytrenowany wyłącznie na zbiorze treningowym; działa na CPU (CC BY-NC 4.0).',
    'el': 'Το μοντέλο αναφοράς του άρθρου: ένα μοντέλο Piper (VITS) πολλών ομιλητών με τις πέντε φωνές, εκπαιδευμένο μόνο στο υποσύνολο εκπαίδευσης· τρέχει σε CPU (CC BY-NC 4.0).',
    'tr': 'Makalenin temel modeli: beş sesin tümünü içeren çok konuşmacılı tek bir Piper (VITS) modeli, yalnızca eğitim bölümüyle eğitildi; CPU üzerinde çalışır (CC BY-NC 4.0).',
    'ar': 'النموذج المرجعي للورقة: نموذج Piper (VITS) واحد متعدد المتحدثين يضم الأصوات الخمسة، مدرَّب على قسم التدريب فقط؛ يعمل على CPU (CC BY-NC 4.0).',
    'he': 'מודל הבסיס של המאמר: מודל Piper (VITS) מרובה דוברים אחד עם כל חמשת הקולות, שאומן על חלוקת האימון בלבד; רץ על CPU (CC BY-NC 4.0).',
    'zh': '论文的基线模型：一个包含全部五个声音的多说话人 Piper（VITS）模型，仅在训练集上训练；可在 CPU 上运行（CC BY-NC 4.0）。',
    'hi': 'शोधपत्र का बेसलाइन मॉडल: पाँचों आवाज़ों वाला एक बहु-वक्ता Piper (VITS) मॉडल, केवल प्रशिक्षण विभाजन पर प्रशिक्षित; CPU पर चलता है (CC BY-NC 4.0)।',
    'ja': '本論文のベースライン：5 つの音声すべてを含む多話者 Piper（VITS）モデル。学習用分割のみで学習し、CPU で動作（CC BY-NC 4.0）。',
    'ko': '논문의 기준 모델: 다섯 목소리를 모두 담은 다화자 Piper(VITS) 모델 하나. 학습 분할만으로 학습했으며 CPU에서 동작(CC BY-NC 4.0).',
}
MODEL_DESC = {
    'ko': {
        'VoXtream3': '80개 언어를 지원하는 스트리밍 제로샷 음성 합성. CPU 코어 하나로 실시간 동작(비상업용 라이선스).',
        'FireRedTTS3': '24개 언어를 지원하는 다국어 제로샷 음성 합성. Qwen3 백본과 RedAE 잠재 표현 위의 확산 트랜스포머로 구성되며, 음성 디자인과 음성 편집도 지원.',
        'mova-tts': '약 1,460시간의 우크라이나어로 미세 조정한 NeuTTS Air. 음성 복제와 이 목소리들의 프리셋 제공.',
        'OmniVoice + LoRA': '제로샷 모델 OmniVoice용 우크라이나어 LoRA. 강세 표시가 있는 텍스트를 읽음.',
        'HolosTTS': 'IPA 음소 기반의 빠른 우크라이나어 음성 합성, 음성 복제 지원. PyTorch, ONNX, MLX, Android.',
        'Higgs Audio v3': '제로샷 음성 복제를 지원하는 다국어 4B 코덱 언어 모델(비상업용 라이선스).',
        'GrainSpeech voices': '기기에서 직접 실행되는 초소형 모델(파라미터 26만 7천 개의 음향 모델 + HiFi-GAN), 목소리마다 하나씩.',
        'TalkToMe': 'M5Stack Cardputer Zero와 Linux/macOS용 오프라인 음성 합성 앱. GrainSpeech 목소리 사용.',
        'Piper voices': '빠른 로컬 VITS 목소리: lada, mykyta, oleksa, tetiana와 다화자 모델.',
        'Ukrainian TTS': 'lada, mykyta, oleksa, tetiana(및 dmytro)의 다화자 VITS(ESPnet) 모델. 자동 강세 부여, 오프라인 Python 패키지와 Telegram 봇 제공.',
        'Balacoon TTS': 'lada, mykyta, tetiana의 다화자 JETS 모델(현재 패키지는 무음만 출력함).',
    },
    'ja': {
        'VoXtream3': '80 言語に対応したストリーミング型ゼロショット音声合成。CPU 1 コアでリアルタイム動作（非商用ライセンス）。',
        'FireRedTTS3': '24 言語に対応した多言語ゼロショット音声合成。Qwen3 と RedAE 潜在表現上の拡散 Transformer。声のデザインと音声編集にも対応。',
        'mova-tts': '約 1,460 時間のウクライナ語でファインチューニングした NeuTTS Air。音声クローンと、これらの声のプリセット。',
        'OmniVoice + LoRA': 'ゼロショットモデル OmniVoice 用のウクライナ語 LoRA。アクセント記号付きのテキストを読む。',
        'HolosTTS': 'IPA 音素にもとづく高速なウクライナ語音声合成、音声クローン対応。PyTorch、ONNX、MLX、Android。',
        'Higgs Audio v3': 'ゼロショット音声クローンに対応した多言語 4B コーデック言語モデル（非商用ライセンス）。',
        'GrainSpeech voices': 'デバイス上で動く超小型モデル（26.7 万パラメータの音響モデル + HiFi-GAN）、声ごとに 1 つ。',
        'TalkToMe': 'M5Stack Cardputer Zero と Linux/macOS 向けのオフライン音声合成アプリ。GrainSpeech の声を使用。',
        'Piper voices': '高速なローカル VITS 音声：lada、mykyta、oleksa、tetiana と多話者モデル。',
        'Ukrainian TTS': 'lada、mykyta、oleksa、tetiana（と dmytro）の多話者 VITS（ESPnet）。自動アクセント付与、オフライン Python パッケージ、Telegram ボット。',
        'Balacoon TTS': 'lada、mykyta、tetiana の多話者 JETS モデル（パッケージは現在無音しか出力しない）。',
    },
    'zh': {
        'VoXtream3': '支持 80 种语言的流式零样本语音合成，单个 CPU 核心即可实时运行（非商业许可）。',
        'FireRedTTS3': '支持 24 种语言的多语种零样本语音合成：Qwen3 主干 + 基于 RedAE 潜变量的扩散 Transformer；还支持音色设计和语音编辑。',
        'mova-tts': '在约 1460 小时乌克兰语上微调的 NeuTTS Air；支持声音克隆，并提供这些声音的预设。',
        'OmniVoice + LoRA': '零样本模型 OmniVoice 的乌克兰语 LoRA，可朗读带重音标记的文本。',
        'HolosTTS': '基于 IPA 音素的快速乌克兰语语音合成，支持声音克隆；提供 PyTorch、ONNX、MLX 和 Android 版本。',
        'Higgs Audio v3': '多语言 4B 编解码器语言模型，支持零样本声音克隆（非商业许可）。',
        'GrainSpeech voices': '可在设备端运行的微型模型（26.7 万参数声学模型 + HiFi-GAN），每个声音一个。',
        'TalkToMe': '面向 M5Stack Cardputer Zero 及 Linux/macOS 的离线语音合成应用，使用 GrainSpeech 声音。',
        'Piper voices': '快速的本地 VITS 声音：lada、mykyta、oleksa、tetiana 以及一个多说话人模型。',
        'Ukrainian TTS': 'lada、mykyta、oleksa、tetiana（以及 dmytro）的多说话人 VITS（ESPnet）模型；自动重音，离线 Python 包和 Telegram 机器人。',
        'Balacoon TTS': 'lada、mykyta 和 tetiana 的多说话人 JETS 模型（该软件包目前只输出静音）。',
    },
    'hi': {
        'VoXtream3': '80 भाषाओं में स्ट्रीमिंग ज़ीरो-शॉट TTS, एक CPU कोर पर रीयल टाइम में (गैर-व्यावसायिक लाइसेंस)।',
        'FireRedTTS3': '24 भाषाओं में बहुभाषी ज़ीरो-शॉट TTS: Qwen3 बैकबोन + RedAE लेटेंट पर डिफ़्यूज़न ट्रांसफ़ॉर्मर; आवाज़ डिज़ाइन और वाक् संपादन भी।',
        'mova-tts': 'लगभग 1,460 घंटे यूक्रेनी पर फ़ाइन-ट्यून किया गया NeuTTS Air; आवाज़ क्लोनिंग और इन आवाज़ों के प्रीसेट।',
        'OmniVoice + LoRA': 'ज़ीरो-शॉट मॉडल OmniVoice के लिए यूक्रेनी LoRA, बलाघात चिह्नों वाला पाठ पढ़ता है।',
        'HolosTTS': 'IPA स्वनिमों पर तेज़ यूक्रेनी वाक् संश्लेषण, आवाज़ क्लोनिंग के साथ; PyTorch, ONNX, MLX, Android।',
        'Higgs Audio v3': 'ज़ीरो-शॉट आवाज़ क्लोनिंग वाला बहुभाषी 4B कोडेक भाषा मॉडल (गैर-व्यावसायिक लाइसेंस)।',
        'GrainSpeech voices': 'डिवाइस पर चलने वाले बहुत छोटे मॉडल (2.67 लाख पैरामीटर का ध्वनिक मॉडल + HiFi-GAN), हर आवाज़ के लिए एक।',
        'TalkToMe': 'M5Stack Cardputer Zero और Linux/macOS के लिए ऑफ़लाइन TTS ऐप, GrainSpeech आवाज़ों के साथ।',
        'Piper voices': 'तेज़ स्थानीय VITS आवाज़ें: lada, mykyta, oleksa, tetiana और एक बहु-वक्ता मॉडल।',
        'Ukrainian TTS': 'lada, mykyta, oleksa, tetiana (और dmytro) के लिए बहु-वक्ता VITS (ESPnet) मॉडल; स्वचालित बलाघात, ऑफ़लाइन Python पैकेज और Telegram बॉट।',
        'Balacoon TTS': 'lada, mykyta और tetiana के लिए बहु-वक्ता JETS मॉडल (पैकेज अभी केवल मौन देता है)।',
    },
    'ar': {
        'VoXtream3': 'تركيب كلام متدفق دون أمثلة بـ80 لغة، في الزمن الحقيقي على نواة معالج واحدة (رخصة غير تجارية).',
        'FireRedTTS3': 'تركيب كلام صفري متعدد اللغات بـ24 لغة: عمود Qwen3 الفقري ومحوّل انتشار على تمثيلات RedAE الكامنة؛ ويدعم أيضًا تصميم الصوت وتحرير الكلام.',
        'mova-tts': 'NeuTTS Air بعد ضبطه على نحو 1460 ساعة من الأوكرانية؛ استنساخ الصوت وإعدادات مسبقة لهذه الأصوات.',
        'OmniVoice + LoRA': 'محوِّل LoRA أوكراني لنموذج OmniVoice للاستنساخ دون أمثلة، يقرأ نصًّا مُعلَّمًا بالنبر.',
        'HolosTTS': 'تركيب كلام أوكراني سريع على فونيمات IPA مع استنساخ الصوت؛ PyTorch وONNX وMLX وAndroid.',
        'Higgs Audio v3': 'نموذج لغوي متعدد اللغات بحجم 4B قائم على ترميز الصوت، مع استنساخ الصوت دون أمثلة (رخصة غير تجارية).',
        'GrainSpeech voices': 'نماذج صغيرة جدًّا تعمل على الجهاز (نموذج صوتي بـ267 ألف معامل + HiFi-GAN)، نموذج لكل صوت.',
        'TalkToMe': 'تطبيق تركيب كلام دون اتصال لجهاز M5Stack Cardputer Zero ولأنظمة Linux وmacOS، بأصوات GrainSpeech.',
        'Piper voices': 'أصوات VITS محلية سريعة: lada وmykyta وoleksa وtetiana ونموذج متعدد المتحدثين.',
        'Ukrainian TTS': 'نموذج VITS ‏(ESPnet) متعدد المتحدثين لـlada وmykyta وoleksa وtetiana (وdmytro)، مع نبر تلقائي، وحزمة Python تعمل دون اتصال، وبوت Telegram.',
        'Balacoon TTS': 'نموذج JETS متعدد المتحدثين لـlada وmykyta وtetiana (الحزمة تُخرج صمتًا حاليًّا).',
    },
    'he': {
        'VoXtream3': 'סינתזת דיבור בהזרמה ללא דוגמאות (zero-shot) ב‑80 שפות, בזמן אמת על ליבת מעבד אחת (רישיון לא מסחרי).',
        'FireRedTTS3': 'סינתזת דיבור רב-לשונית ללא דוגמאות ב‑24 שפות: שלד Qwen3 וטרנספורמר דיפוזיה על הייצוגים הלטנטיים של RedAE; גם עיצוב קול ועריכת דיבור.',
        'mova-tts': 'NeuTTS Air שכוונן על כ‑1,460 שעות של אוקראינית; שיבוט קול והגדרות מוכנות של הקולות האלה.',
        'OmniVoice + LoRA': 'מתאם LoRA אוקראיני למודל OmniVoice לשיבוט ללא דוגמאות, קורא טקסט המסומן בהטעמות.',
        'HolosTTS': 'סינתזת דיבור אוקראינית מהירה על בסיס פונמות IPA, עם שיבוט קול; PyTorch, ONNX, MLX, Android.',
        'Higgs Audio v3': 'מודל שפה רב-לשוני מבוסס קודק בגודל 4B, עם שיבוט קול ללא דוגמאות (רישיון לא מסחרי).',
        'GrainSpeech voices': 'מודלים זעירים שרצים על המכשיר (מודל אקוסטי בן 267 אלף פרמטרים + HiFi-GAN), מודל אחד לכל קול.',
        'TalkToMe': 'יישום סינתזת דיבור לא מקוון ל‑M5Stack Cardputer Zero ול‑Linux/macOS, עם הקולות של GrainSpeech.',
        'Piper voices': 'קולות VITS מקומיים ומהירים: lada, mykyta, oleksa, tetiana ומודל מרובה דוברים.',
        'Ukrainian TTS': 'מודל VITS ‏(ESPnet) מרובה דוברים של lada, mykyta, oleksa ו‑tetiana (וגם dmytro), עם הטעמה אוטומטית; חבילת Python לא מקוונת ובוט Telegram.',
        'Balacoon TTS': 'מודל JETS מרובה דוברים של lada, mykyta ו‑tetiana (החבילה מפיקה כרגע רק שקט).',
    },
    'de': {
        'VoXtream3': 'Streaming-Zero-Shot-TTS in 80 Sprachen, Echtzeit auf einem CPU-Kern (nicht kommerzielle Lizenz).',
        'FireRedTTS3': 'Mehrsprachiges Zero-Shot-TTS in 24 Sprachen: Qwen3-Backbone + Diffusion-Transformer über RedAE-Latents; auch Stimmdesign und Sprachbearbeitung.',
        'mova-tts': 'NeuTTS Air, nachtrainiert auf ~1.460 h Ukrainisch; Stimmklonen, Presets dieser Stimmen.',
        'OmniVoice + LoRA': 'Ukrainische LoRA für das Zero-Shot-Modell OmniVoice, liest Text mit Betonungszeichen.',
        'HolosTTS': 'Schnelle ukrainische Sprachsynthese auf IPA-Phonemen mit Stimmklonen; PyTorch, ONNX, MLX, Android.',
        'Higgs Audio v3': 'Mehrsprachiges 4B-Codec-Sprachmodell mit Zero-Shot-Stimmklonen (nicht kommerzielle Lizenz).',
        'GrainSpeech voices': 'Winzige On-Device-Modelle (akustisches Modell mit 267k Parametern + HiFi-GAN), eines pro Stimme.',
        'TalkToMe': 'Offline-TTS-App für den M5Stack Cardputer Zero und Linux/macOS mit den GrainSpeech-Stimmen.',
        'Piper voices': 'Schnelle lokale VITS-Stimmen: lada, mykyta, oleksa, tetiana und ein Mehrsprechermodell.',
        'Ukrainian TTS': 'Mehrsprecher-VITS-Modell (ESPnet) für lada, mykyta, oleksa und tetiana (sowie dmytro), mit automatischer Betonung; Offline-Python-Paket und Telegram-Bot.',
        'Balacoon TTS': 'Mehrsprecher-JETS-Modell für lada, mykyta und tetiana (das Paket gibt derzeit Stille aus).',
    },
    'fr': {
        'VoXtream3': 'TTS zero-shot en streaming dans 80 langues, en temps réel sur un seul cœur CPU (licence non commerciale).',
        'FireRedTTS3': 'TTS zero-shot multilingue en 24 langues : Qwen3 + transformeur de diffusion sur les latents RedAE ; aussi conception de voix et édition de la parole.',
        'mova-tts': 'NeuTTS Air affiné sur ~1 460 h d’ukrainien ; clonage de voix, préréglages de ces voix.',
        'OmniVoice + LoRA': 'LoRA ukrainienne pour le modèle zero-shot OmniVoice, lit un texte accentué.',
        'HolosTTS': 'Synthèse ukrainienne rapide sur phonèmes API avec clonage de voix ; PyTorch, ONNX, MLX, Android.',
        'Higgs Audio v3': 'Modèle de langage à codec multilingue de 4B avec clonage de voix zero-shot (licence non commerciale).',
        'GrainSpeech voices': 'Modèles minuscules embarqués (modèle acoustique de 267k paramètres + HiFi-GAN), un par voix.',
        'TalkToMe': 'Application TTS hors ligne pour le M5Stack Cardputer Zero et Linux/macOS, avec les voix GrainSpeech.',
        'Piper voices': 'Voix VITS locales rapides : lada, mykyta, oleksa, tetiana et un modèle multi-locuteurs.',
        'Ukrainian TTS': 'Modèle VITS (ESPnet) multi-locuteurs pour lada, mykyta, oleksa et tetiana (ainsi que dmytro), avec accentuation automatique ; paquet Python hors ligne et bot Telegram.',
        'Balacoon TTS': 'Modèle JETS multi-locuteurs pour lada, mykyta et tetiana (le paquet produit actuellement du silence).',
    },
    'es': {
        'VoXtream3': 'TTS zero-shot en streaming en 80 idiomas, en tiempo real con un solo núcleo de CPU (licencia no comercial).',
        'FireRedTTS3': 'TTS zero-shot multilingüe en 24 idiomas: Qwen3 + transformer de difusión sobre los latentes de RedAE; también diseño de voz y edición del habla.',
        'mova-tts': 'NeuTTS Air ajustado con unas 1460 h de ucraniano; clonación de voz y ajustes predefinidos de estas voces.',
        'OmniVoice + LoRA': 'LoRA ucraniana para el modelo zero-shot OmniVoice; lee texto con marcas de acento.',
        'HolosTTS': 'Síntesis rápida del ucraniano a partir de fonemas del AFI, con clonación de voz; PyTorch, ONNX, MLX, Android.',
        'Higgs Audio v3': 'Modelo de lenguaje multilingüe de 4B basado en códec, con clonación de voz zero-shot (licencia no comercial).',
        'GrainSpeech voices': 'Modelos diminutos que se ejecutan en el propio dispositivo (modelo acústico de 267 000 parámetros + HiFi-GAN), uno por voz.',
        'TalkToMe': 'Aplicación de TTS sin conexión para el M5Stack Cardputer Zero y Linux/macOS, con las voces de GrainSpeech.',
        'Piper voices': 'Voces VITS locales y rápidas: lada, mykyta, oleksa, tetiana y un modelo multilocutor.',
        'Ukrainian TTS': 'Modelo VITS (ESPnet) multilocutor de lada, mykyta, oleksa y tetiana (además de dmytro), con acentuación automática; paquete de Python sin conexión y bot de Telegram.',
        'Balacoon TTS': 'Modelo JETS multilocutor de lada, mykyta y tetiana (por ahora el paquete solo produce silencio).',
    },
    'pt': {
        'VoXtream3': 'TTS zero-shot em streaming em 80 línguas, em tempo real num único núcleo de CPU (licença não comercial).',
        'FireRedTTS3': 'TTS zero-shot multilingue em 24 línguas: Qwen3 + transformer de difusão sobre os latentes do RedAE; também design de voz e edição de fala.',
        'mova-tts': 'NeuTTS Air afinado com cerca de 1460 h de ucraniano; clonagem de voz e predefinições destas vozes.',
        'OmniVoice + LoRA': 'LoRA ucraniana para o modelo zero-shot OmniVoice; lê texto com marcas de acento.',
        'HolosTTS': 'Síntese rápida do ucraniano a partir de fonemas do AFI, com clonagem de voz; PyTorch, ONNX, MLX, Android.',
        'Higgs Audio v3': 'Modelo de linguagem multilingue de 4B baseado em codec, com clonagem de voz zero-shot (licença não comercial).',
        'GrainSpeech voices': 'Modelos minúsculos que correm no próprio dispositivo (modelo acústico de 267 000 parâmetros + HiFi-GAN), um por voz.',
        'TalkToMe': 'Aplicação de TTS offline para o M5Stack Cardputer Zero e Linux/macOS, com as vozes do GrainSpeech.',
        'Piper voices': 'Vozes VITS locais e rápidas: lada, mykyta, oleksa, tetiana e um modelo multilocutor.',
        'Ukrainian TTS': 'Modelo VITS (ESPnet) multilocutor de lada, mykyta, oleksa e tetiana (e ainda dmytro), com acentuação automática; pacote Python offline e bot do Telegram.',
        'Balacoon TTS': 'Modelo JETS multilocutor de lada, mykyta e tetiana (de momento, o pacote só produz silêncio).',
    },
    'it': {
        'VoXtream3': 'TTS zero-shot in streaming in 80 lingue, in tempo reale su un solo core della CPU (licenza non commerciale).',
        'FireRedTTS3': 'TTS zero-shot multilingue in 24 lingue: Qwen3 + transformer di diffusione sui latenti di RedAE; anche progettazione della voce ed editing del parlato.',
        'mova-tts': 'NeuTTS Air ottimizzato con circa 1460 h di ucraino; clonazione della voce e preset di queste voci.',
        'OmniVoice + LoRA': 'LoRA ucraina per il modello zero-shot OmniVoice; legge testo con i segni d’accento.',
        'HolosTTS': 'Sintesi rapida dell’ucraino a partire da fonemi IPA, con clonazione della voce; PyTorch, ONNX, MLX, Android.',
        'Higgs Audio v3': 'Modello linguistico multilingue da 4B basato su codec, con clonazione della voce zero-shot (licenza non commerciale).',
        'GrainSpeech voices': 'Modelli minuscoli che girano direttamente sul dispositivo (modello acustico da 267.000 parametri + HiFi-GAN), uno per voce.',
        'TalkToMe': 'App di TTS offline per M5Stack Cardputer Zero e Linux/macOS, con le voci di GrainSpeech.',
        'Piper voices': 'Voci VITS locali e veloci: lada, mykyta, oleksa, tetiana e un modello multi-speaker.',
        'Ukrainian TTS': 'Modello VITS (ESPnet) multi-speaker di lada, mykyta, oleksa e tetiana (oltre a dmytro), con accentazione automatica; pacchetto Python offline e bot di Telegram.',
        'Balacoon TTS': 'Modello JETS multi-speaker di lada, mykyta e tetiana (per ora il pacchetto produce solo silenzio).',
    },
    'pl': {
        'VoXtream3': 'Strumieniowa synteza mowy zero-shot w\u00a080 językach, w\u00a0czasie rzeczywistym na jednym rdzeniu CPU (licencja niekomercyjna).',
        'FireRedTTS3': 'Wielojęzyczna synteza mowy zero-shot w\u00a024 językach: Qwen3 + transformer dyfuzyjny w\u00a0przestrzeni ukrytej RedAE; także projektowanie głosu i\u00a0edycja mowy.',
        'mova-tts': 'NeuTTS Air dostrojony na ok. 1460 h mowy ukraińskiej; klonowanie głosu i\u00a0gotowe ustawienia tych głosów.',
        'OmniVoice + LoRA': 'Ukraińska LoRA dla modelu zero-shot OmniVoice; czyta tekst z\u00a0oznaczonym akcentem.',
        'HolosTTS': 'Szybka synteza mowy ukraińskiej z\u00a0fonemów IPA, z\u00a0klonowaniem głosu; PyTorch, ONNX, MLX, Android.',
        'Higgs Audio v3': 'Wielojęzyczny model językowy 4B oparty na kodeku, z\u00a0klonowaniem głosu zero-shot (licencja niekomercyjna).',
        'GrainSpeech voices': 'Maleńkie modele działające bezpośrednio na urządzeniu (model akustyczny o\u00a0267 tys. parametrów + HiFi-GAN), po jednym na głos.',
        'TalkToMe': 'Aplikacja TTS offline dla M5Stack Cardputer Zero oraz Linuksa i\u00a0macOS, z\u00a0głosami GrainSpeech.',
        'Piper voices': 'Szybkie lokalne głosy VITS: lada, mykyta, oleksa, tetiana oraz model z\u00a0wieloma mówcami.',
        'Ukrainian TTS': 'Model VITS (ESPnet) z\u00a0wieloma mówcami: lada, mykyta, oleksa i\u00a0tetiana (a\u00a0także dmytro), z\u00a0automatycznym akcentowaniem; pakiet Pythona działający offline i\u00a0bot w\u00a0Telegramie.',
        'Balacoon TTS': 'Model JETS z\u00a0wieloma mówcami: lada, mykyta i\u00a0tetiana (pakiet obecnie generuje tylko ciszę).',
    },
    'el': {
        'VoXtream3': 'Zero-shot TTS με ροή (streaming) σε 80 γλώσσες, σε πραγματικό χρόνο σε έναν μόνο πυρήνα CPU (μη εμπορική άδεια).',
        'FireRedTTS3': 'Πολύγλωσσο zero-shot TTS σε 24 γλώσσες: Qwen3 + transformer διάχυσης πάνω στις λανθάνουσες αναπαραστάσεις του RedAE· επίσης σχεδίαση φωνής και επεξεργασία ομιλίας.',
        'mova-tts': 'NeuTTS Air, προσαρμοσμένο σε περίπου 1.460 ώρες ουκρανικών· κλωνοποίηση φωνής και έτοιμες ρυθμίσεις για αυτές τις φωνές.',
        'OmniVoice + LoRA': 'Ουκρανικό LoRA για το zero-shot μοντέλο OmniVoice· διαβάζει κείμενο με σημάδια τονισμού.',
        'HolosTTS': 'Γρήγορη σύνθεση ουκρανικής ομιλίας από φωνήματα IPA, με κλωνοποίηση φωνής· PyTorch, ONNX, MLX, Android.',
        'Higgs Audio v3': 'Πολύγλωσσο γλωσσικό μοντέλο 4B βασισμένο σε codec, με zero-shot κλωνοποίηση φωνής (μη εμπορική άδεια).',
        'GrainSpeech voices': 'Μικροσκοπικά μοντέλα που τρέχουν στην ίδια τη συσκευή (ακουστικό μοντέλο 267.000 παραμέτρων + HiFi-GAN), ένα για κάθε φωνή.',
        'TalkToMe': 'Εφαρμογή TTS εκτός σύνδεσης για το M5Stack Cardputer Zero και Linux/macOS, με τις φωνές του GrainSpeech.',
        'Piper voices': 'Γρήγορες τοπικές φωνές VITS: lada, mykyta, oleksa, tetiana και ένα μοντέλο πολλών ομιλητών.',
        'Ukrainian TTS': 'Μοντέλο VITS (ESPnet) πολλών ομιλητών για lada, mykyta, oleksa και tetiana (καθώς και dmytro), με αυτόματο τονισμό· πακέτο Python εκτός σύνδεσης και bot στο Telegram.',
        'Balacoon TTS': 'Μοντέλο JETS πολλών ομιλητών για lada, mykyta και tetiana (προς το παρόν το πακέτο βγάζει μόνο σιωπή).',
    },
    'tr': {
        'VoXtream3': '80 dilde akış tabanlı (streaming) zero-shot TTS; tek bir CPU çekirdeğinde gerçek zamanlı çalışır (ticari olmayan lisans).',
        'FireRedTTS3': '24 dilde çok dilli zero-shot TTS: Qwen3 omurgası + RedAE gizil temsilleri üzerinde çalışan bir difüzyon transformer; ses tasarımı ve konuşma düzenleme de destekler.',
        'mova-tts': 'Yaklaşık 1.460 saatlik Ukraynaca veriyle ince ayar yapılmış NeuTTS Air; ses klonlama ve bu seslerin hazır ayarları.',
        'OmniVoice + LoRA': 'Zero-shot modeli OmniVoice için Ukraynaca LoRA; vurgu işaretli metin okur.',
        'HolosTTS': 'IPA fonemlerine dayalı hızlı Ukraynaca konuşma sentezi, ses klonlama desteğiyle; PyTorch, ONNX, MLX, Android.',
        'Higgs Audio v3': 'Zero-shot ses klonlama özellikli, kodek tabanlı çok dilli 4B dil modeli (ticari olmayan lisans).',
        'GrainSpeech voices': 'Doğrudan cihaz üzerinde çalışan küçücük modeller (267.000 parametreli akustik model + HiFi-GAN), her ses için bir tane.',
        'TalkToMe': 'M5Stack Cardputer Zero ve Linux/macOS için GrainSpeech sesleriyle çalışan çevrim dışı TTS uygulaması.',
        'Piper voices': 'Hızlı yerel VITS sesleri: lada, mykyta, oleksa, tetiana ve çok konuşmacılı bir model.',
        'Ukrainian TTS': 'lada, mykyta, oleksa ve tetiana (ayrıca dmytro) için otomatik vurgulamalı, çok konuşmacılı VITS (ESPnet) modeli; çevrim dışı Python paketi ve Telegram botu.',
        'Balacoon TTS': 'lada, mykyta ve tetiana için çok konuşmacılı JETS modeli (paket şu an yalnızca sessizlik üretiyor).',
    },
}

TG_LINK = (
    '<a href="https://t.me/shalenamotion" rel="noopener" target="_blank" dir="ltr">'
    'Telegram @shalenamotion</a>'
)  # kateryna's voice talent
# "how the corpus was recorded": heading and caption of the studio video of lada
RECV = {
    'en': (
        'Behind the recordings',
        'lada, one of the voices of the corpus, reading in the studio (from her Instagram story, 15 s).',
    ),
    'uk': (
        'Як записували корпус',
        'Лада, один із голосів корпусу, начитує текст у студії (з її історії в Instagram, 15 с).',
    ),
    'de': (
        'Hinter den Aufnahmen',
        'lada, eine Stimme des Korpus, beim Einlesen im Studio (aus ihrer Instagram-Story, 15 s).',
    ),
    'fr': (
        'Les coulisses des enregistrements',
        'lada, voix du corpus, en train de lire en studio (extrait de sa story Instagram, 15 s).',
    ),
    'es': (
        'Detrás de las grabaciones',
        'lada, una de las voces del corpus, leyendo en el estudio (de su historia de Instagram, 15\u00a0s).',
    ),
    'pt': (
        'Nos bastidores das gravações',
        'lada, uma das vozes do corpus, a ler no estúdio (da sua história no Instagram, 15\u00a0s).',
    ),
    'it': (
        'Dietro le registrazioni',
        'lada, una delle voci del corpus, mentre legge in studio (dalla sua storia su Instagram, 15\u00a0s).',
    ),
    'pl': (
        'Kulisy nagrań',
        'lada, jeden z\u00a0głosów korpusu, czyta w\u00a0studiu (z\u00a0jej relacji na Instagramie, 15\u00a0s).',
    ),
    'el': (
        'Πίσω από τις ηχογραφήσεις',
        'Η lada, μία από τις φωνές του σώματος ομιλίας, διαβάζει στο στούντιο (από το story της στο Instagram, 15\u00a0δευτ.).',
    ),
    'tr': (
        'Kayıtların perde arkası',
        'Derlemin seslerinden biri olan lada stüdyoda okurken (Instagram hikâyesinden, 15\u00a0sn).',
    ),
    'ar': ('خلف التسجيلات', 'لادا، إحدى أصوات المدوَّنة، تقرأ في الاستوديو (من قصتها على Instagram، ‏15 ثانية).'),
    'zh': ('录音幕后', '语料库的声音之一 lada 在录音室朗读（摘自她的 Instagram 快拍，15 秒）。'),
    'ja': (
        '録音の舞台裏',
        'コーパスの声のひとり lada がスタジオで朗読している様子（本人の Instagram ストーリーより、15 秒）。',
    ),
    'he': ('מאחורי ההקלטות', 'lada, אחד הקולות של הקורפוס, מקליטה באולפן (מתוך הסטורי שלה ב‑Instagram,‏ 15 שנ׳).'),
    'ko': (
        '녹음 현장',
        '코퍼스의 목소리 중 한 명인 lada가 스튜디오에서 낭독하는 모습(본인의 Instagram 스토리 중에서, 15초).',
    ),
    'hi': ('रिकॉर्डिंग के पीछे', 'कॉर्पस की एक आवाज़ lada स्टूडियो में पढ़ते हुए (उनकी Instagram स्टोरी से, 15 सेकंड)।'),
}
# Web fonts per page language (Google Fonts, served with unicode-range subsets); Inter covers Latin (incl. Turkish and Polish), Cyrillic and Greek
FONTS = {
    'ar': 'family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&',
    'he': 'family=Noto+Sans+Hebrew:wght@400;500;600;700&',
    'zh': 'family=Noto+Sans+SC:wght@400;500;700&',
    'ja': 'family=Noto+Sans+JP:wght@400;500;700&',
    'ko': 'family=Noto+Sans+KR:wght@400;500;700&',
    'hi': 'family=Noto+Sans+Devanagari:wght@400;500;600;700&',
}
# translations of the paper (paper/i18n/<lang>/main.pdf) and the labels of their links
TRANSLATED = ['uk', 'de', 'fr', 'ar', 'zh', 'hi', 'ja', 'he', 'ko', 'es', 'pt', 'it', 'el', 'tr', 'pl']
PAPER_TR = {
    'uk': ('Стаття (PDF)', 'Англійський оригінал (PDF)'),
    'de': ('Artikel (PDF)', 'Englisches Original (PDF)'),
    'fr': ('Article (PDF)', 'Original anglais (PDF)'),
    'es': ('Artículo (PDF)', 'Original en inglés (PDF)'),
    'pt': ('Artigo (PDF)', 'Original em inglês (PDF)'),
    'it': ('Articolo (PDF)', 'Originale in inglese (PDF)'),
    'pl': ('Artykuł (PDF)', 'Oryginał angielski (PDF)'),
    'el': ('Άρθρο (PDF)', 'Αγγλικό πρωτότυπο (PDF)'),
    'tr': ('Makale (PDF)', 'İngilizce orijinal (PDF)'),
    'ar': ('الورقة (PDF)', 'الأصل الإنجليزي (PDF)'),
    'he': ('מאמר (PDF)', 'המקור באנגלית (PDF)'),
    'zh': ('论文（PDF）', '英文原文（PDF）'),
    'hi': ('शोधपत्र (PDF)', 'अंग्रेज़ी मूल (PDF)'),
    'ja': ('論文（PDF）', '英語原文（PDF）'),
    'ko': ('논문 (PDF)', '영어 원문 (PDF)'),
}
AUTHOR_URL = {
    'Mykhailo Mulesa': 'https://huggingface.co/Mikhailo',
    'Dmytro Karaush': 'https://huggingface.co/dkaraush',
    'Serhiy Stetskovych': 'https://huggingface.co/patriotyk',
    'Boson AI': 'https://www.boson.ai/',
    'Nikita Torgashov': 'https://huggingface.co/herimor',
    'Dmytro Makovieiev': 'https://huggingface.co/dmytro-m',
    'Rhasspy': 'https://github.com/rhasspy',
    'Clement Ruhm': 'https://huggingface.co/clementruhm',
    'Yurii Paniv': 'https://huggingface.co/robinhad',
    'FireRed Team': 'https://huggingface.co/FireRedTeam',
    'Yehor Smoliakov': 'https://huggingface.co/Yehor',
}
MODELS = {
    'eval': [
        (
            'mova-tts',
            'Mykhailo Mulesa',
            'NeuTTS Air fine-tuned on ~1,460 h of Ukrainian; voice cloning, presets of these voices.',
            'NeuTTS Air, донавчена на ~1 460 год української; клонування голосу, пресети цих голосів.',
            [('Hugging Face', 'https://huggingface.co/Mikhailo/mova-tts')],
        ),
        (
            'OmniVoice + LoRA',
            'Dmytro Karaush',
            'Ukrainian LoRA for the OmniVoice zero-shot model, reads stressed text.',
            'Українська LoRA для zero-shot моделі OmniVoice, читає текст із наголосами.',
            [('Hugging Face', 'https://huggingface.co/dkaraush/omnivoice-lora-uk')],
        ),
        (
            'HolosTTS',
            'Serhiy Stetskovych',
            'Fast Ukrainian TTS on IPA phonemes with voice cloning; PyTorch, ONNX, MLX, Android.',
            'Швидкий український синтез на фонемах IPA з клонуванням голосу; PyTorch, ONNX, MLX, Android.',
            [
                ('Hugging Face', 'https://huggingface.co/patriotyk/HolosTTS'),
                ('Demo', 'https://huggingface.co/spaces/patriotyk/HolosTTS'),
            ],
        ),
        (
            'Higgs Audio v3',
            'Boson AI',
            'Multilingual 4B codec language model with zero-shot voice cloning (non-commercial licence).',
            'Багатомовна 4B кодекова мовна модель із zero-shot клонуванням голосу (некомерційна ліцензія).',
            [
                ('Hugging Face', 'https://huggingface.co/bosonai/higgs-audio-v3-tts-4b'),
                ('transformers port', 'https://huggingface.co/multimodalart/higgs-audio-v3-tts-4b-transformers'),
            ],
        ),
        (
            'VoXtream3',
            'Nikita Torgashov',
            'Streaming zero-shot TTS in 80 languages, real time on one CPU core (non-commercial licence).',
            'Потоковий zero-shot синтез 80 мовами, у реальному часі на одному ядрі CPU (некомерційна ліцензія).',
            [
                ('Hugging Face', 'https://huggingface.co/herimor/voxtream3'),
                ('Demo', 'https://huggingface.co/spaces/herimor/voxtream3'),
                ('GitHub', 'https://github.com/herimor/voxtream'),
            ],
        ),
        (
            'FireRedTTS3',
            'FireRed Team',
            'Multilingual zero-shot TTS in 24 languages: Qwen3 backbone + diffusion transformer over RedAE latents; also voice design and speech editing.',
            'Багатомовний zero-shot синтез 24 мовами: Qwen3 + дифузійний трансформер над латентами RedAE; також дизайн голосу й редагування мовлення.',
            [
                ('Hugging Face', 'https://huggingface.co/FireRedTeam/FireRedTTS3'),
                ('Demo', 'https://huggingface.co/spaces/patriotyk/firered-tts3'),
            ],
        ),
    ],
    'built': [
        (
            'OpenTTS-UK Piper',
            'Yehor Smoliakov',
            'Baseline of the paper: one multi-speaker Piper (VITS) model with all five voices, trained on the training split only; runs on a CPU (CC BY-NC 4.0).',
            'Базова модель статті: одна багатодикторська модель Piper (VITS) з усіма п’ятьма голосами, навчена лише на навчальній вибірці; працює на CPU (CC BY-NC 4.0).',
            [
                ('Hugging Face', 'https://huggingface.co/Yehor/opentts-uk-piper'),
                ('Demo', 'https://huggingface.co/spaces/Yehor/opentts-uk-piper-demo'),
                ('Demo (Pyodide)', 'https://huggingface.co/spaces/Yehor/opentts-uk-piper-numpy'),
            ],
        ),
        (
            'GrainSpeech voices',
            'Dmytro Makovieiev',
            'Tiny on-device models (267k-parameter acoustic model + HiFi-GAN), one per voice.',
            'Крихітні моделі для пристроїв (акустична модель на 267 тис. параметрів + HiFi-GAN), по одній на голос.',
            [
                ('mykyta', 'https://huggingface.co/dmytro-m/uk-tts-mykyta'),
                ('oleksa', 'https://huggingface.co/dmytro-m/uk-tts-oleksa'),
                ('tetiana', 'https://huggingface.co/dmytro-m/uk-tts-tetiana'),
            ],
        ),
        (
            'TalkToMe',
            'Dmytro Makovieiev',
            'Offline TTS app for the M5Stack Cardputer Zero and Linux/macOS, with the GrainSpeech voices.',
            'Офлайн-застосунок синтезу для M5Stack Cardputer Zero та Linux/macOS із голосами GrainSpeech.',
            [('GitHub', 'https://github.com/d4rkmen/talktome')],
        ),
        (
            'Piper voices',
            'Rhasspy',
            'Fast local VITS voices: lada, mykyta, oleksa, tetiana and a multi-speaker model.',
            'Швидкі локальні голоси VITS: lada, mykyta, oleksa, tetiana і багатодикторська модель.',
            [
                ('lada', PV + 'lada'),
                ('mykyta', PV + 'mykyta'),
                ('oleksa', PV + 'oleksa'),
                ('tetiana', PV + 'tetiana'),
                ('multi-speaker', PV + 'ukrainian_tts'),
                ('Piper', 'https://github.com/rhasspy/piper'),
            ],
        ),
        (
            'Ukrainian TTS',
            'Yurii Paniv',
            'Multi-speaker VITS (ESPnet) of lada, mykyta, oleksa and tetiana (plus dmytro), with automatic stress; offline Python package and Telegram bot.',
            'Багатодикторська VITS (ESPnet) для lada, mykyta, oleksa і tetiana (а також dmytro) з автоматичним наголошуванням; офлайн-пакет Python і Telegram-бот.',
            [('GitHub', 'https://github.com/robinhad/ukrainian-tts'), ('Telegram', 'https://t.me/uk_tts_bot')],
        ),
        (
            'Balacoon TTS',
            'Clement Ruhm',
            'Multi-speaker JETS model of lada, mykyta and tetiana (the package currently outputs silence).',
            'Багатодикторська модель JETS для lada, mykyta і tetiana (пакет зараз видає тишу).',
            [('Hugging Face', 'https://huggingface.co/balacoon/tts')],
        ),
    ],
}

SOCIAL = [
    (
        'GitHub',
        'https://github.com/egorsmkv',
        'M8 0a8 8 0 0 0-2.53 15.59c.4.07.55-.17.55-.38v-1.33c-2.23.48-2.7-1.07-2.7-1.07-.36-.93-.89-1.17-.89-1.17'
        '-.73-.5.06-.49.06-.49.8.06 1.23.83 1.23.83.72 1.22 1.88.87 2.34.66.07-.52.28-.87.5-1.07-1.78-.2-3.65-.89-3.65'
        '-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.6 7.6 0 0 1 4 0c1.53-1.03 2.2-.82 2.2'
        '-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.28.82 2.15 0 3.07-1.87 3.75-3.66 3.95.29.25.54.73.54 1.48v2.2c0 .21.15'
        '.46.55.38A8 8 0 0 0 8 0z',
    ),
    (
        'X',
        'https://x.com/yehor_smoliakov',
        'M12.6 1h2.3L9.9 6.8 15.8 15h-4.6L7.6 10.2 3.4 15H1.1l5.4-6.2L.8 1h4.7l3.3 4.4zM11.8 13.6h1.3L4.9 2.3H3.5z',
    ),
    (
        'LinkedIn',
        'https://www.linkedin.com/in/yehor-smoliakov/',
        'M13.6 0H2.4A2.4 2.4 0 0 0 0 2.4v11.2A2.4 2.4 0 0 0 2.4 16h11.2a2.4 2.4 0 0 0 2.4-2.4V2.4A2.4 2.4 0 0 0 13.6 0zM4.9'
        ' 13.4H2.6V6h2.3zM3.7 5a1.3 1.3 0 1 1 0-2.7 1.3 1.3 0 0 1 0 2.7zm9.7 8.4h-2.3V9.8c0-.9 0-2-1.2-2s-1.4 1-1.4 1.9v3.7'
        'H6.2V6h2.2v1h.1c.3-.6 1.1-1.2 2.2-1.2 2.4 0 2.8 1.5 2.8 3.5z',
    ),
    (
        'ORCID',
        'https://orcid.org/0000-0002-8272-2095',
        'M8 0a8 8 0 1 0 0 16A8 8 0 0 0 8 0zM5.3 11.6h-1V4.9h1zM4.8 4.1a.65.65 0 1 1 0-1.3.65.65 0 0 1 0 1.3zm2 7.5V4.9h2.6'
        'c2.5 0 3.6 1.8 3.6 3.35 0 1.7-1.3 3.35-3.6 3.35zm1-.9h1.5c2.1 0 2.6-1.6 2.6-2.45 0-1.4-.9-2.45-2.6-2.45H7.8z',
    ),
]

TR = json.load(open(HERE / 'translations.json'))  # English translations of the sample sentences
CLONING = ['mova', 'omnivoice', 'holos', 'higgs', 'voxtream', 'firered']
FIGS = ['hours', 'duration', 'speaking_rate', 'f0', 'cer', 'phonemes', 'phoneme_matrix']
HF = 'https://huggingface.co/datasets/Yehor/opentts-uk'
SITE = 'https://egorsmkv.github.io/opentts-paper/'

T = {
    'en': {
        'lang': 'en',
        'prefix': '',
        'title': 'OpenTTS-UK: A Cleaned and Annotated Multi-Speaker Ukrainian Text-to-Speech Corpus',
        'desc': (
            'OpenTTS-UK: 24.45 hours of Ukrainian speech from five speakers at 48 kHz with stress marks, '
            'sentence-disjoint splits and a TTS benchmark. Paper, audio samples and results.'
        ),
        'url': SITE,
        'aff': 'Institute of Information Technologies and Systems of the National Academy of Sciences of Ukraine',
        'links': [('Paper (PDF)', 'opentts-uk.pdf'), ('Dataset on Hugging Face', HF)],
        'h_abs': 'Abstract',
        'abs': """We present OpenTTS-UK, a multi-speaker Ukrainian text-to-speech (TTS) corpus built from five openly
released voices (three female and two male) that read Ukrainian fiction. The original recordings, 37.4 hours in
23,983 utterances, were published with the text as it appears in the books, long silences at the edges, uneven
loudness and no evaluation splits. We describe a reproducible cleaning pipeline: rule-based text normalisation that
keeps stress marks aligned, trimming of silence and loudness normalisation, filtering of text–audio mismatches with
an ASR model, and a check of the stress marks with a stress tagger. The released corpus contains 24.45 hours of
speech in 23,738 utterances at 48 kHz, with train, validation and test splits that never share a sentence, and
provides for every utterance the normalised text, the text with lexical stress, a written form with
digits, the original text, an ASR transcript and its character error rate. As a benchmark, we evaluate open
voice-cloning models and speaker-dependent models on the test split.""",
        'h_glance': 'The corpus at a glance',
        'glance': [
            ('24.45 h', 'of speech at 48 kHz'),
            ('23,738', 'utterances'),
            ('5', 'speakers (3 female, 2 male)'),
            ('1,198', 'test utterances, sentence-disjoint'),
        ],
        'h_samples': 'Audio samples',
        'samples_note': """Two test sentences per speaker (with an English translation), chosen at random among those of 3–7 s (not by quality).
The cloning models copy the voice from one recording of the training split. *GrainSpeech voices and Ukrainian TTS were
trained on these recordings and saw the test sentences; GrainSpeech exists for mykyta, oleksa and tetiana only,
Ukrainian TTS for all speakers except kateryna.""",
        'text': 'Text',
        'na': '—',
        'pending': 'in progress',
        'play': 'Play',
        'theme': 'Toggle dark theme',
        'h_models': 'Models',
        'by': 'by',
        'g_eval': 'Evaluated in the paper',
        'g_built': 'Built on these voices',
        'h_results': 'Benchmark results',
        'results_note': """Automatic metrics on the test split. UTMOS: predicted naturalness (1–5). CER: character error
rate of the w2v-bert-v6 transcript. Fail: share of sentences with CER above 10%. SIM: speaker similarity to the
recording of the same sentence (two recordings of the same speaker: {same:.3f}; of different speakers: {other:.3f}).""",
        'sys': 'System',
        'b_clone': 'Zero-shot voice cloning',
        'b_dep': 'Trained on these recordings (test sentences seen)',
        'rec_same': 'Recordings, same sentences',
        'n': 'Utterances',
        'h_figs': 'Statistics',
        'figs': {
            'hours': 'Hours per speaker and split',
            'duration': 'Utterance duration',
            'speaking_rate': 'Speaking rate',
            'f0': 'Fundamental frequency',
            'cer': 'Text–audio agreement (CER)',
            'phonemes': 'Phoneme frequencies',
            'phoneme_matrix': 'Pairs of adjacent phonemes',
        },
        'prev': 'Previous figure',
        'next': 'Next figure',
        'zoom': 'Open enlarged',
        'close': 'Close',
        'zhint': 'Click the image to zoom in, scroll to pan; Esc to close.',
        'h_use': 'Usage',
        'h_cite': 'Citation',
        'h_lic': 'Licence',
        'lic': """lada, mykyta, oleksa and tetiana: Apache 2.0; kateryna: CC BY-NC (commercial use to be agreed with the
voice talent, {TG}). The audio samples of other systems are shown for research comparison under the licences of those
models.""",
    },
    'uk': {
        'lang': 'uk',
        'prefix': '../',
        'title': 'OpenTTS-UK: очищений і анотований багатодикторський корпус для синтезу українського мовлення',
        'desc': (
            "OpenTTS-UK: 24,45 години українського мовлення п'яти дикторів, 48 кГц, з наголосами, вибірками без "
            'спільних речень і бенчмарком синтезу мовлення. Стаття, аудіоприклади й результати.'
        ),
        'url': SITE + 'uk/',
        'aff': 'Інститут інформаційних технологій і систем НАН України',
        'links': [('Стаття (PDF, англ.)', '../opentts-uk.pdf'), ('Датасет на Hugging Face', HF)],
        'h_abs': 'Анотація',
        'abs': """Ми представляємо OpenTTS-UK — багатодикторський корпус для синтезу українського мовлення, створений
з п'яти відкрито опублікованих голосів (три жіночі й два чоловічі), які читають українську художню літературу.
Оригінальні записи (37,4 години, 23 983 фрази) були опубліковані з текстом у книжковому вигляді, довгою тишею на
краях, нерівною гучністю й без поділу на вибірки для оцінювання. Ми описуємо відтворюваний процес очищення:
нормалізацію тексту правилами зі збереженням наголосів, обрізання тиші та нормалізацію гучності, відсіювання
невідповідностей тексту й аудіо за допомогою моделі розпізнавання мовлення та перевірку наголосів моделлю
наголошування. Опублікований корпус містить 24,45 години мовлення в 23 738 фразах із частотою 48 кГц, вибірки
train, validation і test, які не мають спільних речень, а для кожної фрази — нормалізований текст,
текст із наголосами, запис із цифрами, оригінальний текст, транскрипт ASR і його CER. Як бенчмарк ми оцінюємо на
тестовій вибірці відкриті моделі клонування голосу й моделі, навчені на окремих дикторах.""",
        'h_glance': 'Корпус коротко',
        'glance': [
            ('24,45 год', 'мовлення, 48 кГц'),
            ('23 738', 'фраз'),
            ('5', 'дикторів (3 жінки, 2 чоловіки)'),
            ('1 198', 'тестових фраз без спільних речень'),
        ],
        'h_samples': 'Аудіоприклади',
        'samples_note': """По два тестові речення на диктора (з перекладом англійською), вибрані випадково серед речень тривалістю 3–7 с (не за
якістю). Моделі клонування копіюють голос з одного запису навчальної вибірки. *Голоси GrainSpeech і Ukrainian TTS
навчено на цих записах, тож тестові речення вони вже бачили; GrainSpeech є лише для mykyta, oleksa і tetiana,
Ukrainian TTS — для всіх дикторів, крім kateryna.""",
        'text': 'Текст',
        'na': '—',
        'pending': 'синтезується',
        'play': 'Слухати',
        'theme': 'Перемкнути темну тему',
        'h_models': 'Моделі',
        'by': 'автор:',
        'g_eval': 'Оцінені в статті',
        'g_built': 'Створені на цих голосах',
        'h_results': 'Результати бенчмарку',
        'results_note': """Автоматичні метрики на тестовій вибірці. UTMOS: передбачена природність (1–5). CER: частка
помилок символів у транскрипті w2v-bert-v6. Fail: частка речень із CER понад 10%. SIM: схожість голосу із записом
того самого речення (два записи одного диктора: {same:.3f}; різних дикторів: {other:.3f}).""",
        'sys': 'Система',
        'b_clone': 'Zero-shot клонування голосу',
        'b_dep': 'Навчені на цих записах (тестові речення бачили)',
        'rec_same': 'Записи, ті самі речення',
        'n': 'Фраз',
        'h_figs': 'Статистика',
        'figs': {
            'hours': 'Години за дикторами й вибірками',
            'duration': 'Тривалість фраз',
            'speaking_rate': 'Темп мовлення',
            'f0': 'Частота основного тону',
            'cer': 'Відповідність тексту й аудіо (CER)',
            'phonemes': 'Частоти фонем',
            'phoneme_matrix': 'Пари сусідніх фонем',
        },
        'prev': 'Попередній графік',
        'next': 'Наступний графік',
        'zoom': 'Відкрити збільшеним',
        'close': 'Закрити',
        'zhint': 'Клікніть на зображення, щоб збільшити, прокручуйте для огляду; Esc — закрити.',
        'h_use': 'Використання',
        'h_cite': 'Цитування',
        'h_lic': 'Ліцензія',
        'lic': """lada, mykyta, oleksa і tetiana — Apache 2.0; kateryna — CC BY-NC (комерційне використання — за
згодою дикторки, {TG}). Аудіоприклади інших систем наведено для дослідницького порівняння на умовах ліцензій цих моделей.""",
    },
    'de': {
        'lang': 'de',
        'prefix': '../',
        'title': 'OpenTTS-UK: ein bereinigtes und annotiertes ukrainisches Mehrsprecher-Korpus für die Sprachsynthese',
        'desc': (
            'OpenTTS-UK: 24,45 Stunden ukrainische Sprache von fünf Sprechern bei 48 kHz mit Betonungszeichen, '
            'satzdisjunkten Splits und einem TTS-Benchmark. Artikel, Hörbeispiele und Ergebnisse.'
        ),
        'url': SITE + 'de/',
        'aff': 'Institut für Informationstechnologien und Systeme der Nationalen Akademie der Wissenschaften der Ukraine',
        'links': [('Artikel (PDF, engl.)', '../opentts-uk.pdf'), ('Datensatz auf Hugging Face', HF)],
        'h_abs': 'Zusammenfassung',
        'abs': """Wir stellen OpenTTS-UK vor, ein ukrainisches Mehrsprecher-Korpus für die Sprachsynthese (TTS) aus fünf
offen veröffentlichten Stimmen (drei weiblich, zwei männlich), die ukrainische Belletristik lesen. Die ursprünglichen
Aufnahmen, 37,4 Stunden in 23.983 Äußerungen, wurden mit dem Text in Buchform, langer Stille an den Rändern,
ungleicher Lautheit und ohne Evaluationssplits veröffentlicht. Wir beschreiben eine reproduzierbare Bereinigung:
regelbasierte Textnormalisierung, die die Betonungszeichen erhält, das Kürzen von Stille und die
Lautheitsnormalisierung, das Aussortieren von Text-Audio-Abweichungen mit einem ASR-Modell und eine Prüfung der
Betonungszeichen mit einem Betonungsmodell. Das veröffentlichte Korpus enthält 24,45 Stunden Sprache in 23.738
Äußerungen bei 48 kHz, mit Train-, Validation- und Test-Splits, die keine Sätze gemeinsam haben, und
liefert für jede Äußerung den normalisierten Text, den Text mit Wortbetonung, eine Schreibform mit Ziffern, den
Originaltext, ein ASR-Transkript und dessen Zeichenfehlerrate. Als Benchmark evaluieren wir offene
Stimmklon-Modelle und sprecherabhängige Modelle auf dem Test-Split.""",
        'h_glance': 'Das Korpus auf einen Blick',
        'glance': [
            ('24,45 h', 'Sprache bei 48 kHz'),
            ('23.738', 'Äußerungen'),
            ('5', 'Sprecher (3 weiblich, 2 männlich)'),
            ('1.198', 'Testäußerungen, satzdisjunkt'),
        ],
        'h_samples': 'Hörbeispiele',
        'samples_note': """Zwei Testsätze pro Sprecher (mit deutscher Übersetzung), zufällig aus den Sätzen von 3–7 s
gewählt (nicht nach Qualität). Die Klonmodelle übernehmen die Stimme aus einer Aufnahme des Trainingssplits.
*Die GrainSpeech-Stimmen und Ukrainian TTS wurden auf diesen Aufnahmen trainiert und haben die Testsätze gesehen;
GrainSpeech gibt es nur für mykyta, oleksa und tetiana, Ukrainian TTS für alle Sprecher außer kateryna.""",
        'text': 'Text',
        'na': '—',
        'pending': 'in Arbeit',
        'play': 'Abspielen',
        'theme': 'Dunkles Design umschalten',
        'h_models': 'Modelle',
        'by': 'von',
        'g_eval': 'Im Artikel evaluiert',
        'g_built': 'Auf diesen Stimmen aufgebaut',
        'h_results': 'Benchmark-Ergebnisse',
        'results_note': """Automatische Metriken auf dem Test-Split. UTMOS: vorhergesagte Natürlichkeit (1–5). CER:
Zeichenfehlerrate des w2v-bert-v6-Transkripts. Fail: Anteil der Sätze mit CER über 10 %. SIM: Sprecherähnlichkeit
zur Aufnahme desselben Satzes (zwei Aufnahmen desselben Sprechers: {same:.3f}; verschiedener Sprecher: {other:.3f}).""",
        'sys': 'System',
        'b_clone': 'Zero-Shot-Stimmklonen',
        'b_dep': 'Auf diesen Aufnahmen trainiert (Testsätze gesehen)',
        'rec_same': 'Aufnahmen, dieselben Sätze',
        'n': 'Äußerungen',
        'h_figs': 'Statistik',
        'figs': {
            'hours': 'Stunden pro Sprecher und Split',
            'duration': 'Dauer der Äußerungen',
            'speaking_rate': 'Sprechgeschwindigkeit',
            'f0': 'Grundfrequenz',
            'cer': 'Text-Audio-Übereinstimmung (CER)',
            'phonemes': 'Phonemhäufigkeiten',
            'phoneme_matrix': 'Paare benachbarter Phoneme',
        },
        'prev': 'Vorherige Abbildung',
        'next': 'Nächste Abbildung',
        'zoom': 'Vergrößert öffnen',
        'close': 'Schließen',
        'zhint': 'Zum Vergrößern auf das Bild klicken, zum Verschieben scrollen; Esc schließt.',
        'h_use': 'Verwendung',
        'h_cite': 'Zitieren',
        'h_lic': 'Lizenz',
        'lic': """lada, mykyta, oleksa und tetiana: Apache 2.0; kateryna: CC BY-NC (kommerzielle Nutzung nach Absprache mit
der Sprecherin, {TG}). Die Hörbeispiele anderer Systeme dienen dem wissenschaftlichen Vergleich unter den Lizenzen dieser
Modelle.""",
    },
    'fr': {
        'lang': 'fr',
        'prefix': '../',
        'title': 'OpenTTS-UK : un corpus ukrainien multi-locuteurs nettoyé et annoté pour la synthèse vocale',
        'desc': (
            'OpenTTS-UK : 24,45 heures de parole ukrainienne de cinq locuteurs à 48 kHz avec accents toniques, '
            'partitions sans phrase commune et un benchmark TTS. Article, échantillons audio et résultats.'
        ),
        'url': SITE + 'fr/',
        'aff': 'Institut des technologies et systèmes d’information de l’Académie nationale des sciences d’Ukraine',
        'links': [('Article (PDF, en anglais)', '../opentts-uk.pdf'), ('Jeu de données sur Hugging Face', HF)],
        'h_abs': 'Résumé',
        'abs': """Nous présentons OpenTTS-UK, un corpus ukrainien multi-locuteurs pour la synthèse vocale (TTS) construit à
partir de cinq voix publiées librement (trois féminines et deux masculines) qui lisent de la littérature ukrainienne.
Les enregistrements d’origine, 37,4 heures en 23 983 énoncés, ont été publiés avec le texte tel qu’il figure dans les
livres, de longs silences aux bords, un volume inégal et sans partition d’évaluation. Nous décrivons une chaîne de
nettoyage reproductible : normalisation du texte par règles qui conserve les accents toniques, suppression des
silences et normalisation du volume, filtrage des désaccords texte–audio avec un modèle de reconnaissance vocale et
vérification des accents avec un modèle d’accentuation. Le corpus publié contient 24,45 heures de parole en 23 738
énoncés à 48 kHz, avec des partitions train, validation et test sans phrase commune, et fournit pour
chaque énoncé le texte normalisé, le texte accentué, une forme écrite avec chiffres, le texte d’origine, une
transcription automatique et son taux d’erreur de caractères. Comme benchmark, nous évaluons sur la partition de
test des modèles ouverts de clonage de voix et des modèles dépendants du locuteur.""",
        'h_glance': 'Le corpus en bref',
        'glance': [
            ('24,45 h', 'de parole à 48 kHz'),
            ('23 738', 'énoncés'),
            ('5', 'locuteurs (3 femmes, 2 hommes)'),
            ('1 198', 'énoncés de test, sans phrase commune'),
        ],
        'h_samples': 'Échantillons audio',
        'samples_note': """Deux phrases de test par locuteur (avec traduction française), tirées au hasard parmi celles de
3 à 7 s (pas selon la qualité). Les modèles de clonage copient la voix d’un enregistrement de la partition
d’entraînement. *Les voix GrainSpeech et Ukrainian TTS ont été entraînées sur ces enregistrements et ont vu les phrases de
test ; GrainSpeech n’existe que pour mykyta, oleksa et tetiana, Ukrainian TTS pour tous les locuteurs sauf kateryna.""",
        'text': 'Texte',
        'na': '—',
        'pending': 'en cours',
        'play': 'Écouter',
        'theme': 'Basculer le thème sombre',
        'h_models': 'Modèles',
        'by': 'par',
        'g_eval': 'Évalués dans l’article',
        'g_built': 'Construits sur ces voix',
        'h_results': 'Résultats du benchmark',
        'results_note': """Métriques automatiques sur la partition de test. UTMOS : naturel prédit (1–5). CER : taux
d’erreur de caractères de la transcription w2v-bert-v6. Fail : part des phrases avec un CER supérieur à 10 %. SIM :
similarité du locuteur avec l’enregistrement de la même phrase (deux enregistrements du même locuteur : {same:.3f} ;
de locuteurs différents : {other:.3f}).""",
        'sys': 'Système',
        'b_clone': 'Clonage de voix zero-shot',
        'b_dep': 'Entraînés sur ces enregistrements (phrases de test vues)',
        'rec_same': 'Enregistrements, mêmes phrases',
        'n': 'Énoncés',
        'h_figs': 'Statistiques',
        'figs': {
            'hours': 'Heures par locuteur et partition',
            'duration': 'Durée des énoncés',
            'speaking_rate': 'Débit de parole',
            'f0': 'Fréquence fondamentale',
            'cer': 'Accord texte–audio (CER)',
            'phonemes': 'Fréquences des phonèmes',
            'phoneme_matrix': 'Paires de phonèmes adjacents',
        },
        'prev': 'Figure précédente',
        'next': 'Figure suivante',
        'zoom': 'Ouvrir en grand',
        'close': 'Fermer',
        'zhint': 'Cliquez sur l’image pour zoomer, faites défiler pour vous déplacer ; Échap pour fermer.',
        'h_use': 'Utilisation',
        'h_cite': 'Citation',
        'h_lic': 'Licence',
        'lic': """lada, mykyta, oleksa et tetiana : Apache 2.0 ; kateryna : CC BY-NC (usage commercial à convenir avec la
locutrice, {TG}). Les échantillons des autres systèmes sont présentés à des fins de comparaison scientifique, sous les
licences de ces modèles.""",
    },
    'es': {
        'lang': 'es',
        'prefix': '../',
        'title': 'OpenTTS-UK: un corpus ucraniano multilocutor depurado y anotado para la síntesis de voz',
        'desc': (
            'OpenTTS-UK: 24,45 horas de habla ucraniana de cinco locutores a 48 kHz con marcas de acento, '
            'particiones sin oraciones compartidas y un benchmark de TTS. Artículo, muestras de audio y resultados.'
        ),
        'url': SITE + 'es/',
        'aff': 'Instituto de Tecnologías y Sistemas de Información de la Academia Nacional de Ciencias de Ucrania',
        'links': [('Artículo (PDF, en inglés)', '../opentts-uk.pdf'), ('Conjunto de datos en Hugging Face', HF)],
        'h_abs': 'Resumen',
        'abs': """Presentamos OpenTTS-UK, un corpus ucraniano multilocutor para la síntesis de voz (TTS) construido a partir de
cinco voces publicadas en abierto (tres femeninas y dos masculinas) que leen narrativa ucraniana. Las grabaciones
originales, 37,4 horas en 23 983 enunciados, se publicaron con el texto tal como aparece en los libros, largos
silencios en los extremos, un volumen desigual y sin particiones de evaluación. Describimos un proceso de depuración
reproducible: normalización del texto basada en reglas que mantiene alineadas las marcas de acento, recorte de
silencios y normalización de la sonoridad, filtrado de discrepancias entre texto y audio con un modelo de
reconocimiento automático del habla (ASR) y verificación de las marcas de acento con un etiquetador de acento. El
corpus publicado contiene 24,45 horas de habla en 23 738 enunciados a 48 kHz, con particiones de entrenamiento,
validación y prueba que nunca comparten una oración, y ofrece para cada enunciado el texto
normalizado, el texto con el acento léxico, una forma escrita con cifras, el texto original, una transcripción
automática y su tasa de error de caracteres. Como benchmark, evaluamos en la partición de prueba modelos abiertos de
clonación de voz y modelos dependientes del locutor.""",
        'h_glance': 'El corpus de un vistazo',
        'glance': [
            ('24,45 h', 'de habla a 48 kHz'),
            ('23 738', 'enunciados'),
            ('5', 'locutores (3 mujeres, 2 hombres)'),
            ('1198', 'enunciados de prueba, sin oraciones compartidas'),
        ],
        'h_samples': 'Muestras de audio',
        'samples_note': """Dos oraciones de prueba por locutor (con traducción al español), elegidas al azar entre las de
3 a 7 s (no por su calidad). Los modelos de clonación copian la voz a partir de una grabación de la partición de
entrenamiento. *Las voces de GrainSpeech y Ukrainian TTS se entrenaron con estas grabaciones y ya habían visto las
oraciones de prueba; GrainSpeech solo existe para mykyta, oleksa y tetiana, y Ukrainian TTS, para todos los locutores
salvo kateryna.""",
        'text': 'Texto',
        'na': '—',
        'pending': 'en curso',
        'play': 'Reproducir',
        'theme': 'Activar o desactivar el tema oscuro',
        'h_models': 'Modelos',
        'by': 'por',
        'g_eval': 'Evaluados en el artículo',
        'g_built': 'Creados con estas voces',
        'h_results': 'Resultados del benchmark',
        'results_note': """Métricas automáticas en la partición de prueba. UTMOS: naturalidad predicha (1–5). CER: tasa
de error de caracteres de la transcripción de w2v-bert-v6. Fail: proporción de oraciones con un CER superior al 10 %.
SIM: similitud del locutor con la grabación de la misma oración (dos grabaciones del mismo locutor: {same:.3f};
de locutores distintos: {other:.3f}).""",
        'sys': 'Sistema',
        'b_clone': 'Clonación de voz zero-shot',
        'b_dep': 'Entrenados con estas grabaciones (oraciones de prueba vistas)',
        'rec_same': 'Grabaciones, mismas oraciones',
        'n': 'Enunciados',
        'h_figs': 'Estadísticas',
        'figs': {
            'hours': 'Horas por locutor y partición',
            'duration': 'Duración de los enunciados',
            'speaking_rate': 'Velocidad de habla',
            'f0': 'Frecuencia fundamental',
            'cer': 'Concordancia texto–audio (CER)',
            'phonemes': 'Frecuencias de los fonemas',
            'phoneme_matrix': 'Pares de fonemas adyacentes',
        },
        'prev': 'Figura anterior',
        'next': 'Figura siguiente',
        'zoom': 'Abrir ampliada',
        'close': 'Cerrar',
        'zhint': 'Haga clic en la imagen para ampliarla y desplácese para moverla; Esc para cerrar.',
        'h_use': 'Uso',
        'h_cite': 'Cita',
        'h_lic': 'Licencia',
        'lic': """lada, mykyta, oleksa y tetiana: Apache 2.0; kateryna: CC BY-NC (el uso comercial debe acordarse con la
locutora, {TG}). Las muestras de audio de otros sistemas se muestran con fines de comparación científica, bajo las
licencias de esos modelos.""",
    },
    'pt': {
        'lang': 'pt',
        'prefix': '../',
        'title': 'OpenTTS-UK: um corpus ucraniano multilocutor depurado e anotado para síntese de fala',
        'desc': (
            'OpenTTS-UK: 24,45 horas de fala ucraniana de cinco locutores a 48 kHz, com marcas de acento, '
            'partições sem frases partilhadas e um benchmark de TTS. Artigo, amostras de áudio e resultados.'
        ),
        'url': SITE + 'pt/',
        'aff': 'Instituto de Tecnologias e Sistemas de Informação da Academia Nacional de Ciências da Ucrânia',
        'links': [('Artigo (PDF, em inglês)', '../opentts-uk.pdf'), ('Conjunto de dados no Hugging Face', HF)],
        'h_abs': 'Resumo',
        'abs': """Apresentamos o OpenTTS-UK, um corpus ucraniano multilocutor para síntese de fala (TTS) construído a partir
de cinco vozes publicadas em acesso aberto (três femininas e duas masculinas) que leem ficção ucraniana. As gravações
originais, 37,4 horas em 23 983 enunciados, foram publicadas com o texto tal como aparece nos livros, longos silêncios
nas extremidades, volume irregular e sem partições de avaliação. Descrevemos um processo de depuração reprodutível:
normalização do texto baseada em regras que mantém as marcas de acento alinhadas, corte de silêncios e normalização
da intensidade sonora, filtragem de discrepâncias entre texto e áudio com um modelo de reconhecimento automático de
fala (ASR) e verificação das marcas de acento com um etiquetador de acento. O corpus publicado contém 24,45 horas de
fala em 23 738 enunciados a 48 kHz, com partições de treino, validação e teste que nunca partilham uma frase, e
disponibiliza para cada enunciado o texto normalizado, o texto com o acento lexical, uma forma escrita
com algarismos, o texto original, uma transcrição automática e a respetiva taxa de erro de caracteres. Como
benchmark, avaliamos na partição de teste modelos abertos de clonagem de voz e modelos dependentes do locutor.""",
        'h_glance': 'O corpus num relance',
        'glance': [
            ('24,45 h', 'de fala a 48 kHz'),
            ('23 738', 'enunciados'),
            ('5', 'locutores (3 mulheres, 2 homens)'),
            ('1198', 'enunciados de teste, sem frases partilhadas'),
        ],
        'h_samples': 'Amostras de áudio',
        'samples_note': """Duas frases de teste por locutor (com tradução para português), escolhidas ao acaso entre as de
3 a 7 s (não pela qualidade). Os modelos de clonagem copiam a voz a partir de uma gravação da partição de treino.
*As vozes do GrainSpeech e o Ukrainian TTS foram treinados com estas gravações e já tinham visto as frases de teste;
o GrainSpeech só existe para mykyta, oleksa e tetiana, e o Ukrainian TTS, para todos os locutores exceto kateryna.""",
        'text': 'Texto',
        'na': '—',
        'pending': 'em curso',
        'play': 'Reproduzir',
        'theme': 'Ativar ou desativar o tema escuro',
        'h_models': 'Modelos',
        'by': 'por',
        'g_eval': 'Avaliados no artigo',
        'g_built': 'Criados com estas vozes',
        'h_results': 'Resultados do benchmark',
        'results_note': """Métricas automáticas na partição de teste. UTMOS: naturalidade prevista (1–5). CER: taxa de
erro de caracteres da transcrição do w2v-bert-v6. Fail: proporção de frases com CER superior a 10 %. SIM: semelhança
do locutor com a gravação da mesma frase (duas gravações do mesmo locutor: {same:.3f}; de locutores diferentes:
{other:.3f}).""",
        'sys': 'Sistema',
        'b_clone': 'Clonagem de voz zero-shot',
        'b_dep': 'Treinados com estas gravações (frases de teste já vistas)',
        'rec_same': 'Gravações, mesmas frases',
        'n': 'Enunciados',
        'h_figs': 'Estatísticas',
        'figs': {
            'hours': 'Horas por locutor e partição',
            'duration': 'Duração dos enunciados',
            'speaking_rate': 'Velocidade de fala',
            'f0': 'Frequência fundamental',
            'cer': 'Concordância texto–áudio (CER)',
            'phonemes': 'Frequências dos fonemas',
            'phoneme_matrix': 'Pares de fonemas adjacentes',
        },
        'prev': 'Figura anterior',
        'next': 'Figura seguinte',
        'zoom': 'Abrir ampliada',
        'close': 'Fechar',
        'zhint': 'Clique na imagem para a ampliar e desloque para a mover; Esc para fechar.',
        'h_use': 'Utilização',
        'h_cite': 'Citação',
        'h_lic': 'Licença',
        'lic': """lada, mykyta, oleksa e tetiana: Apache 2.0; kateryna: CC BY-NC (a utilização comercial deve ser acordada
com a locutora, {TG}). As amostras de áudio de outros sistemas são apresentadas para fins de comparação científica,
ao abrigo das licenças desses modelos.""",
    },
    'it': {
        'lang': 'it',
        'prefix': '../',
        'title': 'OpenTTS-UK: un corpus ucraino multi‑speaker, ripulito e annotato, per la sintesi vocale',
        'desc': (
            'OpenTTS-UK: 24,45 ore di parlato ucraino di cinque speaker a 48 kHz con segni d’accento, '
            'partizioni senza frasi in comune e un benchmark di TTS. Articolo, campioni audio e risultati.'
        ),
        'url': SITE + 'it/',
        'aff': 'Istituto di Tecnologie e Sistemi Informativi dell’Accademia Nazionale delle Scienze dell’Ucraina',
        'links': [('Articolo (PDF, in inglese)', '../opentts-uk.pdf'), ('Dataset su Hugging Face', HF)],
        'h_abs': 'Sommario',
        'abs': """Presentiamo OpenTTS-UK, un corpus ucraino multi-speaker per la sintesi vocale (TTS) costruito a partire da
cinque voci pubblicate con licenza aperta (tre femminili e due maschili) che leggono narrativa ucraina. Le
registrazioni originali, 37,4 ore in 23.983 enunciati, erano state pubblicate con il testo così come appare nei libri,
lunghi silenzi alle estremità, volume disomogeneo e nessuna partizione per la valutazione. Descriviamo una pipeline di
pulizia riproducibile: normalizzazione del testo basata su regole che mantiene allineati i segni d’accento, rimozione
dei silenzi e normalizzazione della loudness, filtraggio delle discrepanze tra testo e audio con un modello di
riconoscimento automatico del parlato (ASR) e verifica dei segni d’accento con un tagger dell’accento. Il corpus
pubblicato contiene 24,45 ore di parlato in 23.738 enunciati a 48 kHz, con partizioni di addestramento, validazione e
test che non condividono mai una frase, e fornisce per ogni enunciato il testo normalizzato, il
testo con l’accento lessicale, una forma scritta con le cifre, il testo originale, una trascrizione automatica e il
relativo tasso di errore sui caratteri. Come benchmark, valutiamo sulla partizione di test modelli aperti di
clonazione della voce e modelli dipendenti dallo speaker.""",
        'h_glance': 'Il corpus in breve',
        'glance': [
            ('24,45 h', 'di parlato a 48 kHz'),
            ('23.738', 'enunciati'),
            ('5', 'speaker (3 donne, 2 uomini)'),
            ('1198', 'enunciati di test, senza frasi in comune'),
        ],
        'h_samples': 'Campioni audio',
        'samples_note': """Due frasi di test per speaker (con traduzione italiana), scelte a caso tra quelle di 3–7 s (non
in base alla qualità). I modelli di clonazione copiano la voce da una registrazione della partizione di addestramento.
*Le voci GrainSpeech e Ukrainian TTS sono state addestrate su queste registrazioni e avevano già visto le frasi di
test; GrainSpeech esiste solo per mykyta, oleksa e tetiana, Ukrainian TTS per tutti gli speaker tranne kateryna.""",
        'text': 'Testo',
        'na': '—',
        'pending': 'in corso',
        'play': 'Riproduci',
        'theme': 'Attiva o disattiva il tema scuro',
        'h_models': 'Modelli',
        'by': 'di',
        'g_eval': 'Valutati nell’articolo',
        'g_built': 'Basati su queste voci',
        'h_results': 'Risultati del benchmark',
        'results_note': """Metriche automatiche sulla partizione di test. UTMOS: naturalezza stimata (1–5). CER: tasso di
errore sui caratteri della trascrizione di w2v-bert-v6. Fail: quota di frasi con CER superiore al 10%. SIM: somiglianza
dello speaker con la registrazione della stessa frase (due registrazioni dello stesso speaker: {same:.3f}; di speaker
diversi: {other:.3f}).""",
        'sys': 'Sistema',
        'b_clone': 'Clonazione della voce zero-shot',
        'b_dep': 'Addestrati su queste registrazioni (frasi di test già viste)',
        'rec_same': 'Registrazioni, stesse frasi',
        'n': 'Enunciati',
        'h_figs': 'Statistiche',
        'figs': {
            'hours': 'Ore per speaker e partizione',
            'duration': 'Durata degli enunciati',
            'speaking_rate': 'Velocità di eloquio',
            'f0': 'Frequenza fondamentale',
            'cer': 'Concordanza testo–audio (CER)',
            'phonemes': 'Frequenze dei fonemi',
            'phoneme_matrix': 'Coppie di fonemi adiacenti',
        },
        'prev': 'Figura precedente',
        'next': 'Figura successiva',
        'zoom': 'Apri ingrandita',
        'close': 'Chiudi',
        'zhint': 'Fai clic sull’immagine per ingrandirla e scorri per spostarti; Esc per chiudere.',
        'h_use': 'Utilizzo',
        'h_cite': 'Citazione',
        'h_lic': 'Licenza',
        'lic': """lada, mykyta, oleksa e tetiana: Apache 2.0; kateryna: CC BY-NC (l’uso commerciale va concordato con la
speaker, {TG}). I campioni audio degli altri sistemi sono mostrati a scopo di confronto scientifico, secondo le licenze
dei rispettivi modelli.""",
    },
    'pl': {
        'lang': 'pl',
        'prefix': '../',
        'title': 'OpenTTS-UK: oczyszczony i\u00a0anotowany korpus wielu mówców do syntezy mowy ukraińskiej',
        'desc': (
            'OpenTTS-UK: 24,45 godziny mowy ukraińskiej pięciu mówców przy 48 kHz, z oznaczeniem akcentu, '
            'podzbiorami bez wspólnych zdań i benchmarkiem TTS. Artykuł, próbki audio i wyniki.'
        ),
        'url': SITE + 'pl/',
        'aff': 'Instytut Technologii i Systemów Informacyjnych Narodowej Akademii Nauk Ukrainy',
        'links': [('Artykuł (PDF, po angielsku)', '../opentts-uk.pdf'), ('Zbiór danych na Hugging Face', HF)],
        'h_abs': 'Streszczenie',
        'abs': """Przedstawiamy OpenTTS-UK – ukraiński korpus wielu mówców do syntezy mowy z tekstu (TTS), zbudowany z pięciu
otwarcie udostępnionych głosów (trzech kobiecych i dwóch męskich), które czytają ukraińską prozę. Oryginalne
nagrania, 37,4 godziny w 23 983 wypowiedziach, opublikowano z tekstem w postaci, w jakiej występuje w książkach, z
długą ciszą na początku i końcu, nierówną głośnością i bez podziału na podzbiory ewaluacyjne. Opisujemy odtwarzalny
proces oczyszczania: regułową normalizację tekstu, która zachowuje wyrównanie znaków akcentu, przycinanie ciszy i
normalizację głośności, odfiltrowanie niezgodności między tekstem a nagraniem za pomocą modelu automatycznego
rozpoznawania mowy (ASR) oraz weryfikację znaków akcentu modelem przypisującym akcent. Opublikowany korpus zawiera
24,45 godziny mowy w 23 738 wypowiedziach o częstotliwości próbkowania 48 kHz, z podzbiorami treningowym,
walidacyjnym i testowym, które nie mają wspólnych zdań, i udostępnia dla każdej
wypowiedzi tekst znormalizowany, tekst z akcentem wyrazowym, zapis z cyframi, tekst oryginalny, transkrypcję ASR
oraz jej współczynnik błędów znakowych. Jako benchmark oceniamy na podzbiorze testowym otwarte modele klonowania
głosu i modele zależne od mówcy.""",
        'h_glance': 'Korpus w skrócie',
        'glance': [
            ('24,45 h', 'mowy przy 48 kHz'),
            ('23 738', 'wypowiedzi'),
            ('5', 'mówców (3 kobiety, 2 mężczyzn)'),
            ('1198', 'wypowiedzi testowych, bez wspólnych zdań'),
        ],
        'h_samples': 'Próbki audio',
        'samples_note': """Po dwa zdania testowe na mówcę (z tłumaczeniem na polski), wybrane losowo spośród zdań trwających
3–7 s (nie według jakości). Modele klonujące kopiują głos z jednego nagrania z podzbioru treningowego. *Głosy
GrainSpeech i Ukrainian TTS wytrenowano na tych nagraniach, więc zdania testowe były im już znane; GrainSpeech
istnieje tylko dla głosów mykyta, oleksa i tetiana, a Ukrainian TTS – dla wszystkich mówców oprócz kateryny.""",
        'text': 'Tekst',
        'na': '—',
        'pending': 'w toku',
        'play': 'Odtwórz',
        'theme': 'Przełącz ciemny motyw',
        'h_models': 'Modele',
        'by': 'autor:',
        'g_eval': 'Ocenione w artykule',
        'g_built': 'Oparte na tych głosach',
        'h_results': 'Wyniki benchmarku',
        'results_note': """Metryki automatyczne na podzbiorze testowym. UTMOS: przewidywana naturalność (1–5). CER:
współczynnik błędów znakowych transkrypcji w2v-bert-v6. Fail: odsetek zdań z CER powyżej 10%. SIM: podobieństwo
mówcy do nagrania tego samego zdania (dwa nagrania tego samego mówcy: {same:.3f}; różnych mówców: {other:.3f}).""",
        'sys': 'System',
        'b_clone': 'Klonowanie głosu zero-shot',
        'b_dep': 'Wytrenowane na tych nagraniach (zdania testowe znane)',
        'rec_same': 'Nagrania, te same zdania',
        'n': 'Wypowiedzi',
        'h_figs': 'Statystyki',
        'figs': {
            'hours': 'Godziny według mówcy i podzbioru',
            'duration': 'Czas trwania wypowiedzi',
            'speaking_rate': 'Tempo mowy',
            'f0': 'Częstotliwość podstawowa',
            'cer': 'Zgodność tekstu i audio (CER)',
            'phonemes': 'Częstości fonemów',
            'phoneme_matrix': 'Pary sąsiednich fonemów',
        },
        'prev': 'Poprzedni wykres',
        'next': 'Następny wykres',
        'zoom': 'Otwórz w powiększeniu',
        'close': 'Zamknij',
        'zhint': 'Kliknij obraz, aby go powiększyć, i\u00a0przewijaj, aby się po nim przesuwać; Esc zamyka.',
        'h_use': 'Użycie',
        'h_cite': 'Cytowanie',
        'h_lic': 'Licencja',
        'lic': """lada, mykyta, oleksa i tetiana: Apache 2.0; kateryna: CC BY-NC (użycie komercyjne wymaga uzgodnienia z
lektorką, {TG}). Próbki audio innych systemów zamieszczono w celu porównania naukowego, na warunkach licencji tych
modeli.""",
    },
    'el': {
        'lang': 'el',
        'prefix': '../',
        'title': 'OpenTTS-UK: ένα καθαρισμένο και επισημειωμένο ουκρανικό σώμα ομιλίας πολλών ομιλητών για σύνθεση φωνής',
        'desc': (
            'OpenTTS-UK: 24,45 ώρες ουκρανικής ομιλίας από πέντε ομιλητές στα 48 kHz, με σημάδια τονισμού, '
            'υποσύνολα χωρίς κοινές προτάσεις και ένα benchmark σύνθεσης φωνής. Άρθρο, δείγματα ήχου και αποτελέσματα.'
        ),
        'url': SITE + 'el/',
        'aff': 'Ινστιτούτο Τεχνολογιών και Συστημάτων Πληροφορικής της Εθνικής Ακαδημίας Επιστημών της Ουκρανίας',
        'links': [('Άρθρο (PDF, στα αγγλικά)', '../opentts-uk.pdf'), ('Σύνολο δεδομένων στο Hugging Face', HF)],
        'h_abs': 'Περίληψη',
        'abs': """Παρουσιάζουμε το OpenTTS-UK, ένα ουκρανικό σώμα ομιλίας πολλών ομιλητών για σύνθεση φωνής από κείμενο
(TTS), που κατασκευάστηκε από πέντε ανοιχτά δημοσιευμένες φωνές (τρεις γυναικείες και δύο ανδρικές) οι οποίες
διαβάζουν ουκρανική πεζογραφία. Οι αρχικές ηχογραφήσεις, 37,4 ώρες σε 23.983 εκφωνήματα, δημοσιεύθηκαν με το
κείμενο όπως εμφανίζεται στα βιβλία, μεγάλες σιωπές στα άκρα, ανομοιόμορφη ένταση και χωρίς υποσύνολα αξιολόγησης.
Περιγράφουμε μια αναπαραγώγιμη διαδικασία καθαρισμού: κανονικοποίηση του κειμένου βάσει κανόνων που διατηρεί
ευθυγραμμισμένα τα σημάδια τονισμού, αποκοπή της σιωπής και κανονικοποίηση της ακουστότητας, φιλτράρισμα των
αναντιστοιχιών κειμένου και ήχου με μοντέλο αυτόματης αναγνώρισης ομιλίας (ASR) και έλεγχο των σημαδιών τονισμού με
επισημειωτή τονισμού. Το δημοσιευμένο σώμα περιέχει 24,45 ώρες ομιλίας σε 23.738 εκφωνήματα στα 48 kHz, με
υποσύνολα εκπαίδευσης, επικύρωσης και ελέγχου που δεν μοιράζονται ποτέ καμία πρόταση, και παρέχει
για κάθε εκφώνημα το κανονικοποιημένο κείμενο, το κείμενο με τον λεξικό τόνο, μια γραπτή μορφή με ψηφία, το αρχικό
κείμενο, μια αυτόματη μεταγραφή και το ποσοστό σφάλματος χαρακτήρων της. Ως benchmark, αξιολογούμε στο υποσύνολο
ελέγχου ανοιχτά μοντέλα κλωνοποίησης φωνής και μοντέλα εξαρτώμενα από τον ομιλητή.""",
        'h_glance': 'Το σώμα ομιλίας με μια ματιά',
        'glance': [
            ('24,45 ώρες', 'ομιλίας στα 48 kHz'),
            ('23.738', 'εκφωνήματα'),
            ('5', 'ομιλητές (3 γυναίκες, 2 άνδρες)'),
            ('1.198', 'εκφωνήματα ελέγχου, χωρίς κοινές προτάσεις'),
        ],
        'h_samples': 'Δείγματα ήχου',
        'samples_note': """Δύο προτάσεις ελέγχου ανά ομιλητή (με ελληνική μετάφραση), επιλεγμένες τυχαία ανάμεσα σε όσες
διαρκούν 3–7 δευτ. (όχι με βάση την ποιότητα). Τα μοντέλα κλωνοποίησης αντιγράφουν τη φωνή από μία ηχογράφηση του
υποσυνόλου εκπαίδευσης. *Οι φωνές GrainSpeech και το Ukrainian TTS εκπαιδεύτηκαν σε αυτές τις ηχογραφήσεις και
είχαν ήδη δει τις προτάσεις ελέγχου· το GrainSpeech υπάρχει μόνο για mykyta, oleksa και tetiana, και το Ukrainian TTS
για όλους τους ομιλητές εκτός από την kateryna.""",
        'text': 'Κείμενο',
        'na': '—',
        'pending': 'σε εξέλιξη',
        'play': 'Αναπαραγωγή',
        'theme': 'Εναλλαγή σκοτεινού θέματος',
        'h_models': 'Μοντέλα',
        'by': 'από',
        'g_eval': 'Αξιολογήθηκαν στο άρθρο',
        'g_built': 'Βασισμένα σε αυτές τις φωνές',
        'h_results': 'Αποτελέσματα του benchmark',
        'results_note': """Αυτόματες μετρικές στο υποσύνολο ελέγχου. UTMOS: προβλεπόμενη φυσικότητα (1–5). CER: ποσοστό
σφάλματος χαρακτήρων της μεταγραφής του w2v-bert-v6. Fail: ποσοστό προτάσεων με CER πάνω από 10%. SIM: ομοιότητα
ομιλητή με την ηχογράφηση της ίδιας πρότασης (δύο ηχογραφήσεις του ίδιου ομιλητή: {same:.3f}· διαφορετικών
ομιλητών: {other:.3f}).""",
        'sys': 'Σύστημα',
        'b_clone': 'Κλωνοποίηση φωνής zero-shot',
        'b_dep': 'Εκπαιδευμένα σε αυτές τις ηχογραφήσεις (έχουν δει τις προτάσεις ελέγχου)',
        'rec_same': 'Ηχογραφήσεις, ίδιες προτάσεις',
        'n': 'Εκφωνήματα',
        'h_figs': 'Στατιστικά',
        'figs': {
            'hours': 'Ώρες ανά ομιλητή και υποσύνολο',
            'duration': 'Διάρκεια εκφωνημάτων',
            'speaking_rate': 'Ρυθμός ομιλίας',
            'f0': 'Θεμελιώδης συχνότητα',
            'cer': 'Συμφωνία κειμένου–ήχου (CER)',
            'phonemes': 'Συχνότητες φωνημάτων',
            'phoneme_matrix': 'Ζεύγη διαδοχικών φωνημάτων',
        },
        'prev': 'Προηγούμενο γράφημα',
        'next': 'Επόμενο γράφημα',
        'zoom': 'Άνοιγμα σε μεγέθυνση',
        'close': 'Κλείσιμο',
        'zhint': 'Κάντε κλικ στην εικόνα για μεγέθυνση και κύλιση για μετακίνηση· Esc για κλείσιμο.',
        'h_use': 'Χρήση',
        'h_cite': 'Παραπομπή',
        'h_lic': 'Άδεια χρήσης',
        'lic': """lada, mykyta, oleksa και tetiana: Apache 2.0· kateryna: CC BY-NC (η εμπορική χρήση απαιτεί συμφωνία με
την ομιλήτρια, {TG}). Τα δείγματα ήχου των άλλων συστημάτων παρουσιάζονται για επιστημονική σύγκριση, σύμφωνα με τις
άδειες των αντίστοιχων μοντέλων.""",
    },
    'tr': {
        'lang': 'tr',
        'prefix': '../',
        'title': 'OpenTTS-UK: konuşma sentezi için temizlenmiş ve etiketlenmiş, çok konuşmacılı bir Ukraynaca derlem',
        'desc': (
            'OpenTTS-UK: beş konuşmacıdan 48 kHz’de 24,45 saatlik Ukraynaca konuşma; vurgu işaretleri, ortak cümle '
            'içermeyen bölümler ve bir TTS kıyaslaması. Makale, ses örnekleri ve sonuçlar.'
        ),
        'url': SITE + 'tr/',
        'aff': 'Ukrayna Ulusal Bilimler Akademisi Bilgi Teknolojileri ve Sistemleri Enstitüsü',
        'links': [('Makale (PDF, İngilizce)', '../opentts-uk.pdf'), ('Hugging Face’teki veri kümesi', HF)],
        'h_abs': 'Özet',
        'abs': """Ukrayna edebiyatından metinler okuyan, açık lisansla yayımlanmış beş sesten (üç kadın, iki erkek) oluşturulan
çok konuşmacılı bir Ukraynaca metinden konuşmaya (TTS) derlemi olan OpenTTS-UK’yi sunuyoruz. Toplam 23.983 ifadeden
oluşan 37,4 saatlik özgün kayıtlar; metin kitaplarda geçtiği hâliyle, başta ve sonda uzun sessizliklerle, dengesiz
ses yüksekliğiyle ve değerlendirme bölümleri olmadan yayımlanmıştı. Yeniden üretilebilir bir temizleme süreci
tanımlıyoruz: vurgu işaretlerini hizalı tutan kural tabanlı metin normalleştirme, sessizliklerin kırpılması ve ses
yüksekliğinin normalleştirilmesi, otomatik konuşma tanıma (ASR) modeliyle metin–ses uyumsuzluklarının ayıklanması
ve vurgu işaretlerinin bir vurgu etiketleyicisiyle denetlenmesi. Yayımlanan derlem, 48 kHz’de 23.738 ifadeden oluşan
24,45 saatlik konuşma içerir; eğitim, doğrulama ve test bölümleri birbirleriyle hiçbir cümleyi paylaşmaz.
Her ifade için normalleştirilmiş metin, sözcük vurgusu işaretlenmiş metin, sayıların rakamla yazıldığı biçim, özgün
metin, otomatik transkripsiyon ve bu transkripsiyonun karakter hata oranı verilir. Kıyaslama olarak açık ses klonlama
modellerini ve konuşmacıya bağımlı modelleri test bölümünde değerlendiriyoruz.""",
        'h_glance': 'Bir bakışta derlem',
        'glance': [
            ('24,45 saat', '48 kHz’de konuşma'),
            ('23.738', 'ifade'),
            ('5', 'konuşmacı (3 kadın, 2 erkek)'),
            ('1.198', 'test ifadesi, ortak cümle yok'),
        ],
        'h_samples': 'Ses örnekleri',
        'samples_note': """Her konuşmacı için iki test cümlesi (Türkçe çevirileriyle), 3–7 sn uzunluğundakiler arasından
rastgele seçildi (kaliteye göre değil). Klonlama modelleri sesi, eğitim bölümündeki bir kayıttan kopyalar.
*GrainSpeech sesleri ve Ukrainian TTS bu kayıtlarla eğitildi ve test cümlelerini daha önce gördü; GrainSpeech yalnızca
mykyta, oleksa ve tetiana için, Ukrainian TTS ise kateryna dışındaki tüm konuşmacılar için mevcut.""",
        'text': 'Metin',
        'na': '—',
        'pending': 'hazırlanıyor',
        'play': 'Oynat',
        'theme': 'Koyu temayı aç/kapat',
        'h_models': 'Modeller',
        'by': 'Geliştiren:',
        'g_eval': 'Makalede değerlendirilenler',
        'g_built': 'Bu seslerle geliştirilenler',
        'h_results': 'Kıyaslama sonuçları',
        'results_note': """Test bölümünde otomatik ölçütler. UTMOS: öngörülen doğallık (1–5). CER: w2v-bert-v6
transkripsiyonunun karakter hata oranı. Fail: CER değeri %10’u aşan cümlelerin oranı. SIM: aynı cümlenin kaydıyla
konuşmacı benzerliği (aynı konuşmacının iki kaydı: {same:.3f}; farklı konuşmacılar: {other:.3f}).""",
        'sys': 'Sistem',
        'b_clone': 'Zero-shot ses klonlama',
        'b_dep': 'Bu kayıtlarla eğitilenler (test cümlelerini görmüş)',
        'rec_same': 'Kayıtlar, aynı cümleler',
        'n': 'İfade',
        'h_figs': 'İstatistikler',
        'figs': {
            'hours': 'Konuşmacı ve bölüme göre saat',
            'duration': 'İfade süreleri',
            'speaking_rate': 'Konuşma hızı',
            'f0': 'Temel frekans',
            'cer': 'Metin–ses uyumu (CER)',
            'phonemes': 'Fonem sıklıkları',
            'phoneme_matrix': 'Ardışık fonem çiftleri',
        },
        'prev': 'Önceki şekil',
        'next': 'Sonraki şekil',
        'zoom': 'Büyüterek aç',
        'close': 'Kapat',
        'zhint': 'Büyütmek için görsele tıklayın, gezinmek için kaydırın; kapatmak için Esc.',
        'h_use': 'Kullanım',
        'h_cite': 'Atıf',
        'h_lic': 'Lisans',
        'lic': """lada, mykyta, oleksa ve tetiana: Apache 2.0; kateryna: CC BY-NC (ticari kullanım için konuşmacıyla
anlaşma gerekir, {TG}). Diğer sistemlerin ses örnekleri bilimsel karşılaştırma amacıyla, ilgili modellerin
lisansları kapsamında sunulmaktadır.""",
    },
    'ar': {
        'lang': 'ar',
        'prefix': '../',
        'title': 'OpenTTS-UK: مدوَّنة أوكرانية منقّحة ومشروحة متعددة المتحدثين لتركيب الكلام',
        'desc': (
            'OpenTTS-UK: ‏24.45 ساعة من الكلام الأوكراني لخمسة متحدثين بتردد 48 كيلوهرتز مع علامات النبر، '
            'وأقسام لا تتشارك الجمل، ومعيار لتقييم تركيب الكلام. الورقة والعينات الصوتية والنتائج.'
        ),
        'url': SITE + 'ar/',
        'aff': 'معهد تقنيات وأنظمة المعلومات التابع للأكاديمية الوطنية للعلوم في أوكرانيا',
        'links': [('الورقة (PDF، بالإنجليزية)', '../opentts-uk.pdf'), ('مجموعة البيانات على Hugging Face', HF)],
        'h_abs': 'الملخّص',
        'abs': """نقدّم OpenTTS-UK، وهي مدوَّنة أوكرانية متعددة المتحدثين لتركيب الكلام (TTS) مبنية على خمسة أصوات منشورة
بشكل مفتوح (ثلاثة أصوات نسائية وصوتان رجاليان) تقرأ أدبًا قصصيًّا أوكرانيًّا. نُشرت التسجيلات الأصلية، وهي 37.4 ساعة
في 23983 مقطعًا، مع النص كما يرد في الكتب، وصمت طويل عند الأطراف، وعلوّ صوت غير متجانس، ومن دون أقسام للتقييم. نصف
مسارًا قابلًا لإعادة الإنتاج للتنقيح: تطبيعًا للنص بالقواعد يحافظ على علامات النبر، وقصّ الصمت وتطبيع علوّ الصوت،
واستبعاد حالات عدم التطابق بين النص والصوت باستخدام نموذج للتعرّف على الكلام، وفحص علامات النبر بنموذج للنبر.
تحتوي المدوَّنة المنشورة على 24.45 ساعة من الكلام في 23738 مقطعًا بتردد 48 كيلوهرتز، مع أقسام للتدريب والتحقق
والاختبار لا تتشارك فيما بينها أي جملة، وتوفّر لكل مقطع النص المُطبَّع، والنص مع النبر المعجمي، وصيغة مكتوبة
بالأرقام، والنص الأصلي، ونسخًا آليًّا ومعدّل خطأ الأحرف فيه. وكمعيار للمقارنة، نقيّم على قسم الاختبار نماذج مفتوحة
لاستنساخ الصوت ونماذج خاصة بالمتحدث.""",
        'h_glance': 'المدوَّنة في لمحة',
        'glance': [
            ('24.45 ساعة', 'من الكلام بتردد 48 كيلوهرتز'),
            ('23738', 'مقطعًا'),
            ('5', 'متحدثين (3 نساء ورجلان)'),
            ('1198', 'مقطع اختبار، دون جمل مشتركة'),
        ],
        'h_samples': 'عينات صوتية',
        'samples_note': """جملتا اختبار لكل متحدث (مع ترجمة عربية)، اختيرتا عشوائيًّا من بين الجمل التي تدوم 3–7 ثوانٍ
(لا بحسب الجودة). تنسخ نماذج الاستنساخ الصوت من تسجيل واحد من قسم التدريب. *دُرّبت أصوات GrainSpeech ونموذج
Ukrainian TTS على هذه التسجيلات ورأت جمل الاختبار؛ وGrainSpeech متوفرة لـmykyta وoleksa وtetiana فقط،
وUkrainian TTS لجميع المتحدثين عدا kateryna.""",
        'text': 'النص',
        'na': '—',
        'pending': 'قيد التنفيذ',
        'play': 'تشغيل',
        'theme': 'تبديل الوضع الداكن',
        'h_models': 'النماذج',
        'by': 'إعداد:',
        'g_eval': 'نماذج قُيّمت في الورقة',
        'g_built': 'نماذج بُنيت على هذه الأصوات',
        'h_results': 'نتائج المعيار',
        'results_note': """مقاييس آلية على قسم الاختبار. UTMOS: الطبيعية المتوقعة (1–5). CER: معدّل خطأ الأحرف في نسخ
w2v-bert-v6. Fail: نسبة الجمل التي يتجاوز فيها CER ‏10%. SIM: تشابه المتحدث مع تسجيل الجملة نفسها (تسجيلان للمتحدث
نفسه: {same:.3f}؛ لمتحدثين مختلفين: {other:.3f}).""",
        'sys': 'النظام',
        'b_clone': 'استنساخ الصوت دون أمثلة',
        'b_dep': 'مدرّبة على هذه التسجيلات (رأت جمل الاختبار)',
        'rec_same': 'التسجيلات، الجمل نفسها',
        'n': 'المقاطع',
        'h_figs': 'الإحصاءات',
        'figs': {
            'hours': 'الساعات لكل متحدث وقسم',
            'duration': 'مدة المقاطع',
            'speaking_rate': 'سرعة الكلام',
            'f0': 'التردد الأساسي',
            'cer': 'توافق النص والصوت (CER)',
            'phonemes': 'تكرار الفونيمات',
            'phoneme_matrix': 'أزواج الفونيمات المتجاورة',
        },
        'prev': 'الشكل السابق',
        'next': 'الشكل التالي',
        'zoom': 'فتح بحجم أكبر',
        'close': 'إغلاق',
        'zhint': 'انقر على الصورة للتكبير، ومرّر للتنقل؛ Esc للإغلاق.',
        'h_use': 'الاستخدام',
        'h_cite': 'الاستشهاد',
        'h_lic': 'الترخيص',
        'lic': """lada وmykyta وoleksa وtetiana: ‏Apache 2.0؛ kateryna: ‏CC BY-NC (الاستخدام التجاري بالاتفاق مع صاحبة
الصوت، {TG}). تُعرض العينات الصوتية للأنظمة الأخرى لأغراض المقارنة البحثية وفق تراخيص تلك النماذج.""",
    },
    'he': {
        'lang': 'he',
        'prefix': '../',
        'title': 'OpenTTS-UK: קורפוס אוקראיני מרובה דוברים, מנוקה ומתויג, לסינתזת דיבור',
        'desc': (
            'OpenTTS-UK: ‏24.45 שעות של דיבור אוקראיני מחמישה דוברים ב‑48 קילוהרץ עם סימני הטעמה, '
            'חלוקות ללא משפטים משותפים ומדד השוואה לסינתזת דיבור. מאמר, דוגמאות שמע ותוצאות.'
        ),
        'url': SITE + 'he/',
        'aff': 'המכון לטכנולוגיות ומערכות מידע של האקדמיה הלאומית למדעים של אוקראינה',
        'links': [('מאמר (PDF, באנגלית)', '../opentts-uk.pdf'), ('מערך הנתונים ב‑Hugging Face', HF)],
        'h_abs': 'תקציר',
        'abs': """אנו מציגים את OpenTTS-UK, קורפוס אוקראיני מרובה דוברים להמרת טקסט לדיבור (TTS), שנבנה מחמישה קולות
שפורסמו בגלוי (שלושה קולות נשיים ושניים גבריים) הקוראים ספרות יפה אוקראינית. ההקלטות המקוריות, 37.4 שעות
ב‑23,983 מבעים, פורסמו עם הטקסט כפי שהוא מופיע בספרים, עם שקט ארוך בקצוות, עוצמת קול לא אחידה וללא חלוקות
להערכה. אנו מתארים תהליך ניקוי שניתן לשחזר: נרמול טקסט מבוסס כללים השומר על מיקום סימני ההטעמה, קיצוץ שקט
ונרמול עוצמה, סינון אי-התאמות בין טקסט לשמע באמצעות מודל לזיהוי דיבור (ASR), ובדיקה של סימני ההטעמה באמצעות
מתייג הטעמה. הקורפוס שפורסם מכיל 24.45 שעות דיבור ב‑23,738 מבעים ב‑48 קילוהרץ, עם חלוקות אימון, אימות ומבחן
שאינן חולקות ביניהן אף משפט, ולכל מבע הוא מספק את הטקסט המנורמל, את הטקסט עם ההטעמה המילונית, צורה כתובה
עם ספרות, את הטקסט המקורי, תמליל ASR ואת שיעור שגיאות התווים שלו. כמדד השוואה, אנו מעריכים על חלוקת המבחן מודלים
פתוחים לשיבוט קול ומודלים תלויי-דובר.""",
        'h_glance': 'הקורפוס במבט חטוף',
        'glance': [
            ('24.45 שעות', 'של דיבור ב‑48 קילוהרץ'),
            ('23,738', 'מבעים'),
            ('5', 'דוברים (3 נשים, 2 גברים)'),
            ('1,198', 'מבעי מבחן, ללא משפטים משותפים'),
        ],
        'h_samples': 'דוגמאות שמע',
        'samples_note': """שני משפטי מבחן לכל דובר (עם תרגום לעברית), שנבחרו באקראי מבין המשפטים באורך 3–7 שנ׳ (ולא לפי
איכות). מודלי השיבוט מעתיקים את הקול מהקלטה אחת מחלוקת האימון. *הקולות של GrainSpeech ו‑Ukrainian TTS אומנו על
ההקלטות האלה, ולכן כבר ראו את משפטי המבחן; GrainSpeech קיים רק עבור mykyta, oleksa ו‑tetiana, ו‑Ukrainian TTS עבור
כל הדוברים מלבד kateryna.""",
        'text': 'טקסט',
        'na': '—',
        'pending': 'בתהליך',
        'play': 'השמעה',
        'theme': 'מעבר בין מצב בהיר לכהה',
        'h_models': 'מודלים',
        'by': 'מאת',
        'g_eval': 'הוערכו במאמר',
        'g_built': 'נבנו על בסיס הקולות האלה',
        'h_results': 'תוצאות מדד ההשוואה',
        'results_note': """מדדים אוטומטיים על חלוקת המבחן. UTMOS: טבעיות חזויה (1–5). CER: שיעור שגיאות התווים בתמליל
של w2v‑bert‑v6.‏ Fail: שיעור המשפטים שה‑CER שלהם עולה על 10%. SIM: דמיון הדובר להקלטה של אותו משפט (שתי הקלטות של
אותו דובר: {same:.3f}; של דוברים שונים: {other:.3f}).""",
        'sys': 'מערכת',
        'b_clone': 'שיבוט קול ללא דוגמאות (zero-shot)',
        'b_dep': 'אומנו על ההקלטות האלה (ראו את משפטי המבחן)',
        'rec_same': 'הקלטות, אותם משפטים',
        'n': 'מבעים',
        'h_figs': 'סטטיסטיקה',
        'figs': {
            'hours': 'שעות לפי דובר וחלוקה',
            'duration': 'משך המבעים',
            'speaking_rate': 'קצב דיבור',
            'f0': 'התדר היסודי',
            'cer': 'התאמה בין טקסט לשמע (CER)',
            'phonemes': 'שכיחות הפונמות',
            'phoneme_matrix': 'זוגות של פונמות סמוכות',
        },
        'prev': 'האיור הקודם',
        'next': 'האיור הבא',
        'zoom': 'פתיחה בהגדלה',
        'close': 'סגירה',
        'zhint': 'לחצו על התמונה כדי להגדיל, גללו כדי לנוע בה; Esc לסגירה.',
        'h_use': 'שימוש',
        'h_cite': 'ציטוט',
        'h_lic': 'רישיון',
        'lic': """lada, mykyta, oleksa ו‑tetiana: ‏Apache 2.0; kateryna: ‏CC BY-NC (שימוש מסחרי בתיאום עם
הקריינית, {TG}). דוגמאות השמע של מערכות אחרות מוצגות לצורך השוואה מחקרית, בכפוף לרישיונות של אותם מודלים.""",
    },
    'zh': {
        'lang': 'zh',
        'prefix': '../',
        'title': 'OpenTTS-UK：经过清洗和标注的多说话人乌克兰语语音合成语料库',
        'desc': (
            'OpenTTS-UK：五位说话人、48 kHz、共 24.45 小时的乌克兰语语音，带重音标记、句子互不重叠的数据划分'
            '和语音合成基准。论文、音频样例和结果。'
        ),
        'url': SITE + 'zh/',
        'aff': '乌克兰国家科学院信息技术与系统研究所',
        'links': [('论文（PDF，英文）', '../opentts-uk.pdf'), ('Hugging Face 上的数据集', HF)],
        'h_abs': '摘要',
        'abs': """我们提出 OpenTTS-UK，这是一个多说话人乌克兰语语音合成（TTS）语料库，由五个公开发布的声音（三女两男）
构建，内容为朗读乌克兰语文学作品。原始录音共 37.4 小时、23,983 条语句，发布时文本保持书中原样，两端有较长静音，
响度不均，也没有评测划分。我们描述了一套可复现的清洗流程：保持重音标记对齐的基于规则的文本规范化、静音裁剪与响度
规范化、借助语音识别模型过滤文本与音频不匹配的语句，以及用重音标注模型检查重音标记。发布的语料库包含 48 kHz 下 23,738 条语句、
共 24.45 小时语音，训练集、验证集和测试集之间不共享任何句子；每条语句都提供规范化文本、
带词重音的文本、含数字的书写形式、原始文本、语音识别转写及其字符错误率。作为基准，我们在测试集上评测了开放的
声音克隆模型和特定说话人模型。""",
        'h_glance': '语料库概览',
        'glance': [
            ('24.45 小时', '语音，48 kHz'),
            ('23,738', '条语句'),
            ('5', '位说话人（3 女 2 男）'),
            ('1,198', '条测试语句，句子不重叠'),
        ],
        'h_samples': '音频样例',
        'samples_note': """每位说话人两句测试句（附中文翻译），从时长 3–7 秒的句子中随机选取（并非按质量挑选）。
声音克隆模型从训练集的一条录音中复制声音。*GrainSpeech 声音和 Ukrainian TTS 是在这些录音上训练的，见过测试句；
GrainSpeech 仅有 mykyta、oleksa 和 tetiana，Ukrainian TTS 覆盖除 kateryna 以外的所有说话人。""",
        'text': '文本',
        'na': '—',
        'pending': '生成中',
        'play': '播放',
        'theme': '切换深色主题',
        'h_models': '模型',
        'by': '作者：',
        'g_eval': '论文中评测的模型',
        'g_built': '基于这些声音构建的模型',
        'h_results': '基准结果',
        'results_note': """测试集上的自动指标。UTMOS：预测的自然度（1–5）。CER：w2v-bert-v6 转写的字符错误率。
Fail：CER 超过 10% 的句子比例。SIM：与同一句录音的说话人相似度（同一说话人的两条录音：{same:.3f}；
不同说话人：{other:.3f}）。""",
        'sys': '系统',
        'b_clone': '零样本声音克隆',
        'b_dep': '在这些录音上训练（见过测试句）',
        'rec_same': '录音，相同句子',
        'n': '语句数',
        'h_figs': '统计',
        'figs': {
            'hours': '各说话人和各划分的时长',
            'duration': '语句时长',
            'speaking_rate': '语速',
            'f0': '基频',
            'cer': '文本与音频一致性（CER）',
            'phonemes': '音素频率',
            'phoneme_matrix': '相邻音素对',
        },
        'prev': '上一张图',
        'next': '下一张图',
        'zoom': '放大查看',
        'close': '关闭',
        'zhint': '点击图片放大，滚动查看；按 Esc 关闭。',
        'h_use': '使用方法',
        'h_cite': '引用',
        'h_lic': '许可',
        'lic': """lada、mykyta、oleksa 和 tetiana：Apache 2.0；kateryna：CC BY-NC（商业使用需与配音演员协商，{TG}）。
其他系统的音频样例仅用于研究比较，遵循这些模型各自的许可。""",
    },
    'hi': {
        'lang': 'hi',
        'prefix': '../',
        'title': 'OpenTTS-UK: वाक् संश्लेषण के लिए साफ़ और एनोटेट किया गया बहु-वक्ता यूक्रेनी कॉर्पस',
        'desc': (
            'OpenTTS-UK: पाँच वक्ताओं का 48 kHz पर 24.45 घंटे का यूक्रेनी भाषण, बलाघात चिह्नों, बिना साझा वाक्यों '
            'वाले विभाजनों और TTS बेंचमार्क के साथ। शोधपत्र, ऑडियो नमूने और परिणाम।'
        ),
        'url': SITE + 'hi/',
        'aff': 'यूक्रेन की राष्ट्रीय विज्ञान अकादमी का सूचना प्रौद्योगिकी और प्रणाली संस्थान',
        'links': [('शोधपत्र (PDF, अंग्रेज़ी)', '../opentts-uk.pdf'), ('Hugging Face पर डेटासेट', HF)],
        'h_abs': 'सारांश',
        'abs': """हम OpenTTS-UK प्रस्तुत करते हैं, जो यूक्रेनी वाक् संश्लेषण (TTS) के लिए एक बहु-वक्ता कॉर्पस है। यह पाँच
खुले रूप से प्रकाशित आवाज़ों (तीन महिला और दो पुरुष) से बना है, जो यूक्रेनी कथा-साहित्य पढ़ती हैं। मूल रिकॉर्डिंग,
23,983 उच्चारणों में 37.4 घंटे, किताबों जैसे पाठ, किनारों पर लंबी चुप्पी, असमान ध्वनि-स्तर और बिना मूल्यांकन
विभाजनों के प्रकाशित हुई थीं। हम एक पुनरुत्पादनीय सफ़ाई प्रक्रिया का वर्णन करते हैं: नियम-आधारित पाठ सामान्यीकरण
जो बलाघात चिह्नों को बनाए रखता है, चुप्पी की कटाई और ध्वनि-स्तर का सामान्यीकरण, वाक् पहचान मॉडल से पाठ और ऑडियो
के बेमेल को छाँटना, और बलाघात मॉडल से बलाघात चिह्नों की जाँच। प्रकाशित कॉर्पस में 48 kHz पर 23,738 उच्चारणों में
24.45 घंटे का भाषण है, ट्रेन, वैलिडेशन और टेस्ट विभाजनों के साथ जिनके बीच कोई वाक्य साझा नहीं होता, और
हर उच्चारण के लिए सामान्यीकृत पाठ, शब्द-बलाघात वाला पाठ, अंकों वाला लिखित रूप, मूल पाठ, ASR प्रतिलेख और उसकी अक्षर
त्रुटि दर दी गई है। बेंचमार्क के रूप में, हम टेस्ट विभाजन पर खुले आवाज़-क्लोनिंग मॉडलों और वक्ता-विशिष्ट मॉडलों
का मूल्यांकन करते हैं।""",
        'h_glance': 'कॉर्पस एक नज़र में',
        'glance': [
            ('24.45 घंटे', 'भाषण, 48 kHz'),
            ('23,738', 'उच्चारण'),
            ('5', 'वक्ता (3 महिला, 2 पुरुष)'),
            ('1,198', 'टेस्ट उच्चारण, बिना साझा वाक्य'),
        ],
        'h_samples': 'ऑडियो नमूने',
        'samples_note': """हर वक्ता के दो टेस्ट वाक्य (हिन्दी अनुवाद के साथ), 3–7 सेकंड के वाक्यों में से यादृच्छिक रूप से
चुने गए (गुणवत्ता के आधार पर नहीं)। क्लोनिंग मॉडल ट्रेनिंग विभाजन की एक रिकॉर्डिंग से आवाज़ की नकल करते हैं।
*GrainSpeech आवाज़ें और Ukrainian TTS इन्हीं रिकॉर्डिंग पर प्रशिक्षित हैं और टेस्ट वाक्य देख चुके हैं; GrainSpeech
केवल mykyta, oleksa और tetiana के लिए उपलब्ध है, Ukrainian TTS kateryna को छोड़कर सभी वक्ताओं के लिए।""",
        'text': 'पाठ',
        'na': '—',
        'pending': 'प्रगति पर',
        'play': 'चलाएँ',
        'theme': 'डार्क थीम बदलें',
        'h_models': 'मॉडल',
        'by': 'लेखक:',
        'g_eval': 'शोधपत्र में मूल्यांकित',
        'g_built': 'इन आवाज़ों पर बने मॉडल',
        'h_results': 'बेंचमार्क परिणाम',
        'results_note': """टेस्ट विभाजन पर स्वचालित मेट्रिक। UTMOS: अनुमानित स्वाभाविकता (1–5)। CER: w2v-bert-v6
प्रतिलेख की अक्षर त्रुटि दर। Fail: उन वाक्यों का अनुपात जिनका CER 10% से अधिक है। SIM: उसी वाक्य की रिकॉर्डिंग से
वक्ता समानता (एक ही वक्ता की दो रिकॉर्डिंग: {same:.3f}; अलग वक्ताओं की: {other:.3f})।""",
        'sys': 'प्रणाली',
        'b_clone': 'ज़ीरो-शॉट आवाज़ क्लोनिंग',
        'b_dep': 'इन रिकॉर्डिंग पर प्रशिक्षित (टेस्ट वाक्य देखे गए)',
        'rec_same': 'रिकॉर्डिंग, वही वाक्य',
        'n': 'उच्चारण',
        'h_figs': 'आँकड़े',
        'figs': {
            'hours': 'वक्ता और विभाजन के अनुसार घंटे',
            'duration': 'उच्चारण की अवधि',
            'speaking_rate': 'बोलने की गति',
            'f0': 'मूल आवृत्ति',
            'cer': 'पाठ और ऑडियो की संगति (CER)',
            'phonemes': 'स्वनिमों की आवृत्ति',
            'phoneme_matrix': 'आसन्न स्वनिमों के जोड़े',
        },
        'prev': 'पिछला चित्र',
        'next': 'अगला चित्र',
        'zoom': 'बड़ा करके खोलें',
        'close': 'बंद करें',
        'zhint': 'बड़ा करने के लिए चित्र पर क्लिक करें, देखने के लिए स्क्रॉल करें; बंद करने के लिए Esc।',
        'h_use': 'उपयोग',
        'h_cite': 'उद्धरण',
        'h_lic': 'लाइसेंस',
        'lic': """lada, mykyta, oleksa और tetiana: Apache 2.0; kateryna: CC BY-NC (व्यावसायिक उपयोग आवाज़ कलाकार की
सहमति से, {TG})। अन्य प्रणालियों के ऑडियो नमूने शोध तुलना के लिए उन मॉडलों के लाइसेंस के तहत दिखाए गए हैं।""",
    },
    'ja': {
        'lang': 'ja',
        'prefix': '../',
        'title': 'OpenTTS-UK：クリーニングと注釈を施した多話者ウクライナ語音声合成コーパス',
        'desc': (
            'OpenTTS-UK：5 人の話者による 48 kHz、計 24.45 時間のウクライナ語音声。アクセント記号、文が重複しない'
            'データ分割、音声合成ベンチマーク付き。論文、音声サンプル、結果。'
        ),
        'url': SITE + 'ja/',
        'aff': 'ウクライナ国立科学アカデミー 情報技術・システム研究所',
        'links': [('論文（PDF、英語）', '../opentts-uk.pdf'), ('Hugging Face のデータセット', HF)],
        'h_abs': '概要',
        'abs': """本研究では、ウクライナ語の文学作品を朗読する、公開済みの 5 つの声（女性 3 人、男性 2 人）から構築した
多話者ウクライナ語音声合成（TTS）コーパス OpenTTS-UK を提案する。元の録音（37.4 時間、23,983 発話）は、書籍どおりの
テキスト、両端の長い無音、不均一な音量のまま、評価用の分割なしで公開されていた。本研究では再現可能なクリーニング
手順を示す。アクセント記号の対応を保つ規則ベースのテキスト正規化、無音のトリミングと音量の正規化、音声認識モデル
によるテキストと音声の不一致の除去、アクセント付与モデルによるアクセント記号の検査である。公開するコーパスは 48 kHz で 23,738 発話、
計 24.45 時間の音声を含み、互いに文を共有しない train、validation、test の分割を備え、
各発話について正規化テキスト、語アクセント付きテキスト、数字を含む表記、元のテキスト、音声認識による書き起こしと
その文字誤り率を提供する。ベンチマークとして、テスト分割で公開の音声クローンモデルと話者依存モデルを評価する。""",
        'h_glance': 'コーパスの概要',
        'glance': [
            ('24.45 時間', '音声、48 kHz'),
            ('23,738', '発話'),
            ('5', '話者（女性 3、男性 2）'),
            ('1,198', 'テスト発話、文の重複なし'),
        ],
        'h_samples': '音声サンプル',
        'samples_note': """話者ごとに 2 つのテスト文（日本語訳付き）。長さ 3〜7 秒の文から無作為に選んだもので、品質で
選んではいない。音声クローンモデルは学習分割の録音 1 つから声を複製する。*GrainSpeech の声と Ukrainian TTS はこれらの
録音で学習されており、テスト文を学習時に見ている。GrainSpeech は mykyta、oleksa、tetiana のみ、Ukrainian TTS は
kateryna 以外の全話者。""",
        'text': 'テキスト',
        'na': '—',
        'pending': '生成中',
        'play': '再生',
        'theme': 'ダークテーマの切り替え',
        'h_models': 'モデル',
        'by': '作者：',
        'g_eval': '論文で評価したモデル',
        'g_built': 'これらの声で作られたモデル',
        'h_results': 'ベンチマーク結果',
        'results_note': """テスト分割での自動評価指標。UTMOS：予測された自然さ（1〜5）。CER：w2v-bert-v6 による書き起こしの
文字誤り率。Fail：CER が 10% を超える文の割合。SIM：同じ文の録音との話者類似度（同じ話者の録音 2 つ：{same:.3f}、
異なる話者：{other:.3f}）。""",
        'sys': 'システム',
        'b_clone': 'ゼロショット音声クローン',
        'b_dep': 'これらの録音で学習（テスト文を学習済み）',
        'rec_same': '録音（同じ文）',
        'n': '発話数',
        'h_figs': '統計',
        'figs': {
            'hours': '話者・分割ごとの時間',
            'duration': '発話の長さ',
            'speaking_rate': '発話速度',
            'f0': '基本周波数',
            'cer': 'テキストと音声の一致度（CER）',
            'phonemes': '音素の頻度',
            'phoneme_matrix': '隣接する音素のペア',
        },
        'prev': '前の図',
        'next': '次の図',
        'zoom': '拡大して開く',
        'close': '閉じる',
        'zhint': '画像をクリックで拡大、スクロールで移動、Esc で閉じる。',
        'h_use': '使い方',
        'h_cite': '引用',
        'h_lic': 'ライセンス',
        'lic': """lada、mykyta、oleksa、tetiana：Apache 2.0。kateryna：CC BY-NC（商用利用は声優との合意が必要、{TG}）。
他のシステムの音声サンプルは、研究上の比較のために各モデルのライセンスのもとで掲載している。""",
    },
    'ko': {
        'lang': 'ko',
        'prefix': '../',
        'title': 'OpenTTS-UK: 정제 및 주석 처리된 다화자 우크라이나어 음성 합성 코퍼스',
        'desc': (
            'OpenTTS-UK: 화자 5명의 48 kHz 우크라이나어 음성 24.45시간. 강세 표시, 문장이 겹치지 않는 '
            '데이터 분할, 음성 합성 벤치마크 포함. 논문, 음성 샘플, 결과.'
        ),
        'url': SITE + 'ko/',
        'aff': '우크라이나 국립과학아카데미 정보기술·시스템 연구소',
        'links': [('논문 (PDF, 영어)', '../opentts-uk.pdf'), ('Hugging Face 데이터셋', HF)],
        'h_abs': '초록',
        'abs': """본 연구에서는 우크라이나어 문학 작품을 낭독한 공개 음성 5종(여성 3명, 남성 2명)으로 구축한 다화자
우크라이나어 음성 합성(TTS) 코퍼스 OpenTTS-UK를 제안한다. 원본 녹음(37.4시간, 23,983개 발화)은 책에 실린
그대로의 텍스트, 양 끝의 긴 무음, 고르지 않은 음량을 그대로 지닌 채 평가용 분할 없이 공개되어 있었다. 본 연구는
재현 가능한 정제 절차를 제시한다. 이 절차는 강세 표시의 정렬을 유지하는 규칙 기반 텍스트 정규화, 무음 제거와
음량 정규화, 음성 인식 모델을 이용한 텍스트–음성 불일치 필터링, 강세 태거를 이용한 강세 표시 검사로 이루어진다.
공개하는 코퍼스는 48 kHz의 23,738개 발화, 총 24.45시간의 음성으로 구성되며, 서로 문장을 공유하지 않는
train, validation, test 분할을 갖추고, 각 발화에 대해 정규화된 텍스트, 어휘 강세가 표시된 텍스트, 숫자를 포함한
표기, 원문 텍스트, 음성 인식 전사와 그 문자 오류율을 제공한다. 벤치마크로서 공개 음성 복제 모델과 화자 종속
모델을 test 분할에서 평가한다.""",
        'h_glance': '코퍼스 개요',
        'glance': [
            ('24.45시간', '음성, 48 kHz'),
            ('23,738', '발화'),
            ('5', '화자 (여성 3, 남성 2)'),
            ('1,198', '테스트 발화, 문장 중복 없음'),
        ],
        'h_samples': '음성 샘플',
        'samples_note': """화자별 테스트 문장 2개(한국어 번역 포함). 길이 3–7초인 문장 중에서 품질과 무관하게 무작위로
선정했다. 음성 복제 모델은 학습 분할의 녹음 하나로부터 목소리를 복제한다. *GrainSpeech 목소리와 Ukrainian TTS는
이 녹음으로 학습되었으므로 테스트 문장을 학습 과정에서 접했다. GrainSpeech는 mykyta, oleksa, tetiana만,
Ukrainian TTS는 kateryna를 제외한 모든 화자에 대해 제공된다.""",
        'text': '텍스트',
        'na': '—',
        'pending': '생성 중',
        'play': '재생',
        'theme': '다크 테마 전환',
        'h_models': '모델',
        'by': '제작:',
        'g_eval': '논문에서 평가한 모델',
        'g_built': '이 목소리로 만든 모델',
        'h_results': '벤치마크 결과',
        'results_note': """test 분할에 대한 자동 평가 지표. UTMOS: 예측된 자연스러움(1–5). CER: w2v-bert-v6 전사의
문자 오류율. Fail: CER이 10%를 넘는 문장의 비율. SIM: 같은 문장의 녹음과의 화자 유사도(같은 화자의 녹음 두 개:
{same:.3f}, 서로 다른 화자: {other:.3f}).""",
        'sys': '시스템',
        'b_clone': '제로샷 음성 복제',
        'b_dep': '이 녹음으로 학습 (테스트 문장 학습됨)',
        'rec_same': '녹음 (같은 문장)',
        'n': '발화 수',
        'h_figs': '통계',
        'figs': {
            'hours': '화자·분할별 시간',
            'duration': '발화 길이',
            'speaking_rate': '발화 속도',
            'f0': '기본 주파수',
            'cer': '텍스트–음성 일치도 (CER)',
            'phonemes': '음소 빈도',
            'phoneme_matrix': '인접한 음소 쌍',
        },
        'prev': '이전 그림',
        'next': '다음 그림',
        'zoom': '확대하여 열기',
        'close': '닫기',
        'zhint': '이미지를 클릭하면 확대되고, 스크롤하여 이동하며, Esc 키로 닫습니다.',
        'h_use': '사용법',
        'h_cite': '인용',
        'h_lic': '라이선스',
        'lic': """lada, mykyta, oleksa, tetiana: Apache 2.0. kateryna: CC BY-NC(상업적 이용은 성우와의 협의 필요, {TG}).
다른 시스템의 음성 샘플은 연구 목적의 비교를 위해 각 모델의 라이선스에 따라 게재한다.""",
    },
}

CSS = """
:root{--ink:#1d1d1f;--mute:#5f6368;--line:#e3e3e3;--bg:#fff;--soft:#f6f7f9;--acc:#1b64be;--hover:#eaf2fc;color-scheme:light}
[data-theme=dark]{--ink:#e8eaed;--mute:#a0a6ad;--line:#33373d;--bg:#141619;--soft:#1f2227;--acc:#7cb3f5;--hover:#1c2837;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;-webkit-text-size-adjust:100%;text-size-adjust:100%;-webkit-tap-highlight-color:transparent;font:16px/1.6 "Inter",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;font-feature-settings:"cv11","ss01";-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility;color:var(--ink);background:var(--bg)}
main{max-width:1080px;margin:0 auto;padding:24px 20px 64px}
nav{display:flex;justify-content:flex-end;align-items:center;gap:14px;font-size:14px}
.theme{width:34px;height:34px;border-radius:50%;border:1px solid var(--line);background:var(--bg);color:var(--ink);cursor:pointer;display:grid;place-items:center;padding:0}
.theme:hover{background:var(--hover)}.theme svg{width:16px;height:16px;fill:currentColor}
.theme .sun{display:none}[data-theme=dark] .theme .sun{display:block}[data-theme=dark] .theme .moon{display:none}
[data-theme=dark] figure img{filter:brightness(.92)}
.langsel{position:relative;display:inline-flex;align-items:center}
.langsel svg{position:absolute;inset-inline-start:10px;width:15px;height:15px;fill:var(--mute);pointer-events:none}
.langsel select{appearance:none;-webkit-appearance:none;font:inherit;font-size:14px;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:17px;height:34px;field-sizing:content;padding-block:0;padding-inline:31px 30px;cursor:pointer;
background-image:linear-gradient(45deg,transparent 50%,var(--mute) 50%),linear-gradient(135deg,var(--mute) 50%,transparent 50%);background-size:5px 5px;background-repeat:no-repeat;background-position:right 14px top 15px,right 9px top 15px}
[dir=rtl] .langsel select{background-position:left 9px top 15px,left 14px top 15px}
.langsel select:hover{background-color:var(--hover)}.langsel select:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.vh{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:30px;line-height:1.25;margin:28px 0 12px;text-align:center}
h2{font-size:22px;margin:44px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.authors{text-align:center;color:var(--mute);margin:0}
.authors b{color:var(--ink)}
.social{display:flex;justify-content:center;gap:10px;margin-top:10px}
.social a{width:34px;height:34px;border-radius:50%;border:1px solid var(--line);display:grid;place-items:center;color:var(--ink)}
.social a:hover{background:var(--hover);color:var(--acc);text-decoration:none}.social svg{width:16px;height:16px;fill:currentColor}
.buttons{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin:20px 0}
.buttons a{border:1px solid var(--ink);color:var(--ink);border-radius:999px;padding:6px 16px;font-size:15px}
.buttons a:hover{background:var(--ink);color:var(--bg);text-decoration:none}
.glance{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.glance div{background:var(--soft);border-radius:10px;padding:14px 16px}
.glance b{display:block;font-size:24px}
.glance span{color:var(--mute);font-size:14px}
.note{color:var(--mute);font-size:14px}
.scroll{overflow-x:auto}
.wide{width:min(1440px,calc(100vw - 32px));position:relative;left:50%;transform:translateX(-50%)}
[dir=rtl] .wide{left:auto;right:50%;transform:translateX(50%)}
table{width:100%;font-size:14px}
table{border:1px solid var(--line);border-radius:8px;border-collapse:separate;border-spacing:0;overflow:hidden}
th,td{padding:6px 8px;border-inline-end:1px solid var(--line);border-bottom:1px solid var(--line);text-align:start;vertical-align:middle}
th:last-child,td:last-child{border-inline-end:0}tbody tr:last-child td{border-bottom:0}
thead th{background:var(--soft)}.samples tbody tr:not(:has(.spk)):hover td{background:var(--hover)}
th{font-weight:600;white-space:nowrap}
td.num,th.num{text-align:end;font-variant-numeric:tabular-nums}
tr.sub td:first-child{padding-inline-start:22px;color:var(--mute)}
tr.block td{background:var(--soft);font-style:italic;color:var(--mute)}[lang=ko] tr.block td{font-style:normal}
.samples td,.samples th{padding:8px 6px}
.samples td.txt{min-width:180px;max-width:220px;padding:8px 10px}
.samples thead th{white-space:normal;line-height:1.3}
.spk{font-weight:600;background:var(--soft)}
.recvid{margin:0;display:flex;align-items:center;gap:18px;padding:12px;background:var(--soft);border:1px solid var(--line);border-radius:12px;max-width:560px}
.vbox{position:relative;flex:0 0 132px;aspect-ratio:9/16;border-radius:10px;overflow:hidden;background:#000;cursor:pointer}
.vbox video{width:100%;height:100%;object-fit:cover;display:block}
.vbox button{position:absolute;border:0;padding:0;cursor:pointer;color:#fff;display:grid;place-items:center}
.vbox svg{fill:currentColor}
.vplay{inset:50% auto auto 50%;transform:translate(-50%,-50%);width:44px;height:44px;border-radius:50%;background:rgba(0,0,0,.55);transition:opacity .2s}
.vplay svg{width:18px;height:18px}.vplay .i-pause{display:none}
.vbox.on .vplay .i-play{display:none}.vbox.on .vplay .i-pause{display:inline}
.vbox.on .vplay{opacity:0}.vbox.on:hover .vplay,.vbox.on:focus-within .vplay{opacity:1}
.vfull{top:6px;inset-inline-end:6px;width:26px;height:26px;border-radius:6px;background:rgba(0,0,0,.45);opacity:0;transition:opacity .2s}
.vbox:hover .vfull,.vfull:focus{opacity:1}.vfull svg{width:13px;height:13px}
.vbar{position:absolute;left:0;right:0;bottom:0;height:4px;background:rgba(255,255,255,.25)}
.vbar i{display:block;height:100%;width:0;background:var(--acc)}
.recvid figcaption{color:var(--mute);font-size:14px;line-height:1.55;text-align:start}
.vdur{display:block;margin-top:6px;font-size:12px;font-variant-numeric:tabular-nums}
@media (max-width:480px){.vbox{flex-basis:110px}}.tg{font-weight:400;font-size:13px;margin-inline-start:4px}
.tr{display:block;margin-top:3px;font-size:12.5px;line-height:1.45;color:var(--mute);font-style:italic}
audio{display:none}
.samples th:not(:first-child),.samples td:not(.txt):not(.spk){text-align:center}
.pl{display:inline-flex;align-items:center;gap:6px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin-bottom:8px}
.card{border:1px solid var(--line);border-radius:10px;padding:14px 16px;background:var(--bg)}
.card h3{margin:0;font-size:17px}.card .by{color:var(--mute);font-size:13px;margin:2px 0 6px}
.card p{margin:0 0 8px;font-size:14px}.card .links{display:flex;flex-wrap:wrap;gap:6px 12px;font-size:14px}
h3.grp{font-size:16px;margin:22px 0 10px;color:var(--mute);font-weight:600}
.pl button{width:34px;height:34px;flex:none;border-radius:50%;border:1.5px solid var(--acc);background:var(--bg);color:var(--acc);
 cursor:pointer;display:grid;place-items:center;padding:0;transition:background .15s,color .15s}
.pl button:hover{background:var(--hover)}
.pl button:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.pl.on button{background:var(--acc);color:var(--bg)}
.pl svg{width:14px;height:14px;fill:currentColor}
.pl .pause{display:none}.pl.on .play{display:none}.pl.on .pause{display:block}
.pl .bar{width:32px;height:4px;border-radius:2px;background:var(--line);overflow:hidden;cursor:pointer}
.pl .bar i{display:block;height:100%;width:0;background:var(--acc)}
.pl time{font-size:12px;color:var(--mute);font-variant-numeric:tabular-nums;min-width:28px;text-align:start}
.slider{position:relative;outline:none}
.track{display:grid}.slide{grid-area:1/1;margin:0;visibility:hidden;opacity:0;transition:opacity .25s}
.slide.cur{visibility:visible;opacity:1}
.zoomer{display:block;width:100%;padding:0;border:1px solid var(--line);border-radius:8px;background:#fff;cursor:zoom-in;overflow:hidden}
.zoomer img{display:block;width:100%;height:520px;object-fit:contain}
figcaption{font-size:14px;color:var(--mute);margin-top:6px;text-align:center}
.slider .nav{position:absolute;top:260px;transform:translateY(-50%);z-index:2;width:40px;height:40px;border-radius:50%;
 border:1px solid var(--line);background:var(--bg);color:var(--ink);font-size:26px;line-height:1;cursor:pointer;opacity:.92}
.slider .nav:hover{background:var(--hover)}.slider .prev{inset-inline-start:-14px}.slider .next{inset-inline-end:-14px}
[dir=rtl] .slider .nav{transform:translateY(-50%) scaleX(-1)}
.src{display:block}[dir=rtl] .src{text-align:left}[dir=rtl] td.num,[dir=rtl] th.num{direction:ltr;text-align:left;border-right:0;border-left:1px solid var(--line)}[dir=rtl] td.num:last-child,[dir=rtl] th.num:last-child{border-left:0}[dir=rtl] .pl{direction:ltr}pre{text-align:left}
[lang=ar] body{font-family:"Inter","IBM Plex Sans Arabic","Noto Sans Arabic","Segoe UI",Tahoma,sans-serif;line-height:1.8}
[lang=ar] h1,[lang=ar] h2{line-height:1.5}
[lang=he] body{font-family:"Inter","Noto Sans Hebrew","Arial Hebrew","Segoe UI",Arial,sans-serif;line-height:1.75}
[lang=he] h1,[lang=he] h2{line-height:1.4}
[lang=zh] body{font-family:"Inter","Noto Sans SC","PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;line-height:1.75}
[lang=ja] body{font-family:"Inter","Noto Sans JP","Hiragino Sans","Hiragino Kaku Gothic ProN","Yu Gothic",Meiryo,sans-serif;line-height:1.8}
[lang=ko] body{font-family:"Inter","Noto Sans KR","Apple SD Gothic Neo","Malgun Gothic",sans-serif;line-height:1.75;word-break:keep-all;overflow-wrap:break-word}
[lang=hi] body{font-family:"Inter","Noto Sans Devanagari","Nirmala UI",Mangal,sans-serif;line-height:1.8}
h1,h2,h3{text-wrap:balance}[lang=ja] h1,[lang=zh] h1,[lang=ja] h2{word-break:auto-phrase}
pre,code{font-family:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
[lang=zh] .tr,[lang=ja] .tr,[lang=ko] .tr,[lang=ar] .tr,[lang=he] .tr{font-style:normal}
.thumbs{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin-top:12px}
.thumb{width:84px;height:54px;padding:0;border:2px solid transparent;border-radius:6px;background:#fff;cursor:pointer;overflow:hidden;opacity:.6}
.thumb img{width:100%;height:100%;object-fit:cover}.thumb.cur,.thumb:hover{opacity:1}.thumb.cur{border-color:var(--acc)}
dialog#lightbox{width:100vw;height:100vh;max-width:none;max-height:none;margin:0;padding:0;border:0;background:#0d0f12;color:#eee}
dialog#lightbox::backdrop{background:rgba(0,0,0,.6)}
.lb-bar{display:flex;align-items:center;gap:16px;padding:10px 16px;font-size:14px}.lb-bar .note{color:#aaa;flex:1}
.lb-close{width:36px;height:36px;border-radius:50%;border:1px solid #555;background:transparent;color:#eee;font-size:22px;cursor:pointer}
.lb-view{position:absolute;inset:56px 0 0;overflow:auto;display:flex}
.lb-view img{margin:auto;max-width:96vw;max-height:calc(100vh - 72px);background:#fff;cursor:zoom-in}
.lb-view.big img{max-width:none;max-height:none;cursor:zoom-out}
@media (max-width:700px){.zoomer img{height:auto;max-height:420px}
.slide:not(.cur){position:absolute;inset:0 0 auto 0}/* only the current figure sets the height */.slider .nav{top:50%}
main{padding:16px max(16px,env(safe-area-inset-right)) calc(48px + env(safe-area-inset-bottom)) max(16px,env(safe-area-inset-left))}
h1{font-size:25px;margin-top:20px}h2{font-size:20px;margin-top:36px}
.langsel select{font-size:16px}
.glance{grid-template-columns:1fr 1fr;gap:10px}.glance div{padding:12px}.glance b{font-size:21px}.glance span{font-size:13px}
.wide,[dir=rtl] .wide{width:auto;left:0;right:0;transform:none}
.samples,.samples tbody,.samples tr{display:block}.samples{border:0;overflow:visible}.samples thead{display:none}
.samples tr{display:grid;grid-template-columns:1fr 1fr;border:1px solid var(--line);border-radius:10px;margin-bottom:10px;overflow:hidden}
.samples tr:has(.spk){border:0;margin:18px 0 6px;display:block}
.samples td{display:block;border:0!important;padding:8px 10px}
.samples td.spk{background:none;padding:0;font-size:17px}
.samples td.txt{grid-column:1/-1;max-width:none;min-width:0;background:var(--soft);border-bottom:1px solid var(--line)!important}
.samples td[data-l]::before{content:attr(data-l);display:block;text-align:start;font-size:12px;color:var(--mute);margin-bottom:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.samples td.na{display:none}[dir=rtl] .samples td[data-l]::before{unicode-bidi:plaintext;text-align:right}
.samples tbody tr:not(:has(.spk)):hover td{background:none}.samples tbody tr:not(:has(.spk)):hover td.txt{background:var(--soft)}
.ci{display:none}table{font-size:13px}th,td{padding:6px 5px}
.recvid{gap:14px}.cards{grid-template-columns:1fr}.samples .pl{display:flex}.samples .pl .bar{flex:1;width:auto}}
pre{background:var(--soft);padding:14px;border-radius:8px;overflow-x:auto;font-size:13px}
footer{margin-top:48px;color:var(--mute);font-size:13px;text-align:center}
"""

FAVICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="7" '
    'fill="#1b64be"/><g fill="#fff"><rect x="6" y="12" width="3" height="8" rx="1.5"/>'
    '<rect x="11" y="7" width="3" height="18" rx="1.5"/><rect x="16" y="10" width="3" height="12" rx="1.5"/>'
    '<rect x="21" y="5" width="3" height="22" rx="1.5"/><rect x="26" y="13" width="2" height="6" rx="1"/></g></svg>'
)

BIB = """@misc{smoliakov2026opentts,
  author    = {Yehor Smoliakov},
  title     = {{OpenTTS-UK}: A Cleaned and Annotated Multi-Speaker {U}krainian Text-to-Speech Corpus},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/Yehor/opentts-uk}
}"""

USAGE = """from datasets import load_dataset

ds = load_dataset("Yehor/opentts-uk", "lada", split="train")
row = ds[0]
print(row["text"], row["text_stressed"])
audio = row["audio"]  # Opus, 48 kHz"""


# sample sentences as shown: the stressed text of the dataset, filled in main() from sample_text.json
STRESSED: dict[str, str] = {}


def e(x):
    return html.escape(str(x))


def build_samples(repo, ids, meta):
    have = {}
    for key, _, _ in SYSTEMS:
        for i in ids:
            v = meta[i]['voice']
            src = EVAL / key / v / f'{i}.wav'
            dst = repo / 'samples' / key / f'{i}.mp3'
            if src.exists():
                if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:  # re-encode after a re-run
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(
                        ['ffmpeg', '-loglevel', 'error', '-y', '-i', str(src), '-ac', '1', '-b:a', '64k', str(dst)],
                        check=True,
                    )
                have[(key, i)] = f'samples/{key}/{i}.mp3'
    return have


def model_desc(lang, name):
    return PIPER_DESC[lang] if name == 'OpenTTS-UK Piper' else MODEL_DESC[lang][name]


def results_table(t, res):
    cols = ['UTMOS', 'CER, %', 'Fail, %', 'SIM']

    def row(name, r, sim=True):
        cells = [
            f'{r["utmos"]:.2f}<span class="ci"> ± {r["utmos_ci"]:.2f}</span>',
            f'{100 * r["cer"]:.2f}',
            f'{100 * r["bad"]:.1f}',
            f'{r["sim"]:.3f}' if sim else '—',
        ]
        return (
            f'<tr><td>{e(name)}</td><td class="num">{r["n"]}</td>'
            + ''.join(f'<td class="num">{c}</td>' for c in cells)
            + '</tr>'
        )

    names = {k: (REC[t['lang']] if k == 'gt' else en) for k, en, uk in SYSTEMS}
    L = [
        '<div class="scroll"><table><thead><tr><th>'
        + t['sys']
        + '</th><th class="num">'
        + t['n']
        + '</th>'
        + ''.join(f'<th class="num">{c}</th>' for c in cols)
        + '</tr></thead><tbody>',
        row(names['gt'], res['gt']['all'], sim=False),
        f'<tr class="block"><td colspan="6">{t["b_clone"]}</td></tr>',
    ]
    for k in CLONING:
        if k in res:
            L.append(row(names[k], res[k]['all']))
    dep = [k for k in ('grainspeech', 'robinhad') if k in res]
    if dep:
        L.append(f'<tr class="block"><td colspan="6">{t["b_dep"]}</td></tr>')
    for k in dep:  # each system, then the recordings of the sentences it covers
        L.append(row(names[k].rstrip('*'), res[k]['all']))
        L.append(
            row(f'{t["rec_same"]} ({names[k].rstrip("*")})', res['gt'][f'all_{k}'], sim=False).replace(
                '<tr><td>', '<tr class="sub"><td>', 1
            )
        )
    if 'piper' in res:
        L.append(f'<tr class="block"><td colspan="6">{B_BASE[t["lang"]]}</td></tr>')
        L.append(row(names['piper'], res['piper']['all']))
    L.append('</tbody></table></div>')
    return '\n'.join(L)


def fmt(sec):
    sec = round(sec)
    return f'{sec // 60}:{sec % 60:02d}'


_DUR = {}


def sample_dur(k, i, meta):
    """Duration of a sample from the evaluation metadata, as m:ss."""
    if k == 'gt':
        return fmt(meta[i]['duration'])
    if k not in _DUR:
        f = EVAL / ('meta.jsonl' if k == 'mova' else f'meta_{k}.jsonl')
        _DUR[k] = {m['id']: m['synth_duration'] for m in map(json.loads, open(f))}
    return fmt(_DUR[k][i])


PLAYER_JS = """// Figure slider with thumbnails, arrows, keys and swipe; lightbox with click-to-zoom.
(() => {
  const slider = document.querySelector('.slider');
  if (!slider) return;
  const slides = [...slider.querySelectorAll('.slide')], thumbs = [...document.querySelectorAll('.thumb')];
  let i = 0;
  const go = k => {
    i = (k + slides.length) % slides.length;
    slides.forEach((s, n) => s.classList.toggle('cur', n === i));
    thumbs.forEach((t, n) => t.classList.toggle('cur', n === i));
  };
  slider.querySelector('.prev').onclick = () => go(i - 1);
  slider.querySelector('.next').onclick = () => go(i + 1);
  thumbs.forEach((t, n) => t.onclick = () => go(n));
  slider.addEventListener('keydown', ev => {
    const f = document.dir === 'rtl' ? -1 : 1;  // visual direction: in RTL the next figure is to the left
    if (ev.key === 'ArrowLeft') go(i - f); else if (ev.key === 'ArrowRight') go(i + f);
  });
  let x0 = null;
  slider.addEventListener('touchstart', ev => { x0 = ev.touches[0].clientX; }, {passive: true});
  slider.addEventListener('touchend', ev => {
    if (x0 === null) return;
    const dx = ev.changedTouches[0].clientX - x0; x0 = null;
    const f = document.dir === 'rtl' ? -1 : 1;
    if (Math.abs(dx) > 40) go(dx < 0 ? i + f : i - f);
  });
  const lb = document.getElementById('lightbox'), view = lb.querySelector('.lb-view'), img = view.querySelector('img');
  const open = n => {
    const src = slides[n].querySelector('img');
    img.src = src.src; img.alt = src.alt;
    lb.querySelector('.lb-cap').textContent = slides[n].querySelector('figcaption').textContent;
    view.classList.remove('big'); lb.showModal();
  };
  slides.forEach((s, n) => s.querySelector('.zoomer').onclick = () => open(n));
  img.onclick = ev => {
    const big = view.classList.toggle('big');
    if (big) {  // keep the clicked point under the cursor
      const r = img.getBoundingClientRect(), fx = (ev.clientX - r.left) / r.width, fy = (ev.clientY - r.top) / r.height;
      requestAnimationFrame(() => {
        view.scrollLeft = fx * img.offsetWidth - view.clientWidth / 2;
        view.scrollTop = fy * img.offsetHeight - view.clientHeight / 2;
      });
    }
  };
  lb.querySelector('.lb-close').onclick = () => lb.close();
  lb.addEventListener('keydown', ev => {
    if (ev.key === 'ArrowLeft' || ev.key === 'ArrowRight') {
      const f = document.dir === 'rtl' ? -1 : 1;
      go(i + (ev.key === 'ArrowRight' ? f : -f)); open(i);
    }
  });
  view.addEventListener('click', ev => { if (ev.target === view) lb.close(); });
})();
// Theme toggle: remembers the choice; the default follows the system setting.
document.getElementById('theme').addEventListener('click', () => {
  const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = t;
  localStorage.setItem('theme', t);
});
// One shared audio element for all sample buttons: playing one sample stops the previous one.
(() => {
  const audio = new Audio();
  audio.preload = 'none';
  let cur = null;
  const fmt = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');
  const reset = el => { el.classList.remove('on'); el.querySelector('i').style.width = '0';
    el.querySelector('time').textContent = el.dataset.dur; };
  document.querySelectorAll('.pl').forEach(el => {
    el.dataset.dur = el.querySelector('time').textContent;
    el.querySelector('button').addEventListener('click', () => {
      if (cur === el) { audio.paused ? audio.play() : audio.pause(); return; }
      if (cur) reset(cur);
      cur = el; audio.src = el.dataset.src; audio.play();
    });
    el.querySelector('.bar').addEventListener('click', ev => {
      if (cur !== el || !audio.duration) return;
      const r = ev.currentTarget.getBoundingClientRect();
      audio.currentTime = (ev.clientX - r.left) / r.width * audio.duration;
    });
  });
  audio.addEventListener('play', () => cur && cur.classList.add('on'));
  audio.addEventListener('pause', () => cur && cur.classList.remove('on'));
  audio.addEventListener('timeupdate', () => {
    if (!cur || !audio.duration) return;
    cur.querySelector('i').style.width = (100 * audio.currentTime / audio.duration) + '%';
    cur.querySelector('time').textContent = fmt(audio.currentTime);
  });
  audio.addEventListener('ended', () => { if (cur) reset(cur); cur = null; });
})();

// Compact video: click to play/pause, progress bar, fullscreen; pauses audio samples and vice versa.
(() => {
  document.querySelectorAll('.vbox').forEach(box => {
    const v = box.querySelector('video'), bar = box.querySelector('.vbar i');
    const dur = box.closest('figure').querySelector('.vdur');
    const fmt = s => Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');
    const toggle = () => {
      if (v.paused) { document.querySelectorAll('audio').forEach(a => a.pause()); v.play(); } else v.pause();
    };
    box.addEventListener('click', ev => { if (!ev.target.closest('.vfull')) toggle(); });
    v.addEventListener('play', () => box.classList.add('on'));
    v.addEventListener('pause', () => box.classList.remove('on'));
    v.addEventListener('ended', () => { box.classList.remove('on'); bar.style.width = '0'; });
    v.addEventListener('timeupdate', () => {
      if (v.duration) { bar.style.width = (100 * v.currentTime / v.duration) + '%'; dur.textContent = fmt(v.currentTime) + ' / ' + fmt(v.duration); }
    });
    document.addEventListener('play', ev => { if (ev.target !== v) v.pause(); }, true);
    box.querySelector('.vfull').addEventListener('click', () => {
      (v.requestFullscreen || v.webkitEnterFullscreen || (() => {})).call(v);
      if (v.paused) toggle();
    });
  });
})();
"""


def head_tags(t):
    """SEO, Open Graph, Twitter card, alternates and JSON-LD for one language version."""
    title, desc, url = t['title'], t['desc'], t['url']
    img = SITE + 'og.png'
    ld = [
        {
            '@context': 'https://schema.org',
            '@type': 'ScholarlyArticle',
            'headline': title,
            'name': title,
            'description': desc,
            'inLanguage': t['lang'],
            'url': url,
            'image': img,
            'datePublished': '2026-12-07',
            'author': {
                '@type': 'Person',
                'name': 'Yehor Smoliakov',
                'sameAs': [u for _, u, _ in SOCIAL],
                'affiliation': {'@type': 'Organization', 'name': T['en']['aff'], 'url': 'https://iits.org.ua/'},
            },
            'about': {
                '@type': 'Dataset',
                'name': 'OpenTTS-UK',
                'url': HF,
                'inLanguage': 'uk',
                'license': [
                    'https://www.apache.org/licenses/LICENSE-2.0',  # lada, mykyta, oleksa, tetiana
                    'CC BY-NC',  # kateryna (the voice card states no version)
                ],
                'description': 'Multi-speaker Ukrainian text-to-speech corpus, 24.45 h at 48 kHz, five speakers.',
                'creator': {'@type': 'Person', 'name': 'Yehor Smoliakov'},
            },
            'encoding': {
                '@type': 'MediaObject',
                'contentUrl': SITE + 'opentts-uk.pdf',
                'encodingFormat': 'application/pdf',
            },
        }
    ]
    return [
        f'<meta name="description" content="{e(desc)}">',
        '<meta name="author" content="Yehor Smoliakov">',
        '<meta name="keywords" content="Ukrainian TTS, text-to-speech, speech synthesis, dataset, corpus, '
        'OpenTTS-UK, stress, voice cloning, benchmark, українська мова, синтез мовлення">',
        '<meta name="robots" content="index,follow">',
        '<meta name="theme-color" content="#1b64be">',
        f'<link rel="canonical" href="{url}">',
        *[f'<link rel="alternate" hreflang="{code}" href="{SITE}{path}">' for code, _, path in LANGS],
        f'<link rel="alternate" hreflang="x-default" href="{SITE}">',
        f'<link rel="icon" href="{SITE}favicon.svg" type="image/svg+xml">',
        '<meta property="og:type" content="article">',
        '<meta property="og:site_name" content="OpenTTS-UK">',
        f'<meta property="og:title" content="{e(title)}">',
        f'<meta property="og:description" content="{e(desc)}">',
        f'<meta property="og:url" content="{url}">',
        f'<meta property="og:image" content="{img}">',
        '<meta property="og:image:type" content="image/png">',
        '<meta property="og:image:width" content="1200">',
        '<meta property="og:image:height" content="630">',
        '<meta property="og:image:alt" content="OpenTTS-UK: Ukrainian text-to-speech corpus">',
        f'<meta property="og:locale" content="{LOCALE[t["lang"]]}">',
        *[f'<meta property="og:locale:alternate" content="{LOCALE[c]}">' for c, _, _ in LANGS if c != t['lang']],
        '<meta property="article:author" content="Yehor Smoliakov">',
        '<meta name="twitter:card" content="summary_large_image">',
        '<meta name="twitter:creator" content="@yehor_smoliakov">',
        f'<meta name="twitter:title" content="{e(title)}">',
        f'<meta name="twitter:description" content="{e(desc)}">',
        f'<meta name="twitter:image" content="{img}">',
        '<meta name="citation_title" content="OpenTTS-UK: A Cleaned and Annotated Multi-Speaker Ukrainian '
        'Text-to-Speech Corpus">',
        '<meta name="citation_author" content="Smoliakov, Yehor">',
        '<meta name="citation_publication_date" content="2026">',
        f'<meta name="citation_pdf_url" content="{SITE}opentts-uk.pdf">',
        '<script type="application/ld+json">' + json.dumps(ld[0], ensure_ascii=False) + '</script>',
    ]


def FIGDIR(t):
    """figures in the language of the page when they exist, else the English ones"""
    return f'{t["lang"]}/' if t['lang'] != 'en' and (HERE / 'figs' / t['lang']).is_dir() else ''


def J(t, text):
    """Join a wrapped source string into one line; CJK has no spaces between words."""
    if t['lang'] in ('zh', 'ja'):  # join wrapped lines only, keep spaces inside a line (e.g. "48 kHz")
        return ''.join(line.strip() for line in text.splitlines())
    return ' '.join(text.split())


def sync_sources(repo):
    """Copy the LaTeX sources of the paper and its translations, and the scripts, into the site repo."""

    def cp(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)

    paper = ROOT / 'paper'
    for f in ('main.tex', 'references.bib', 'tab_tts.tex', 'make_tab_tts.py'):
        cp(paper / f, repo / 'paper' / f)
    cp(paper / 'i18n/translate_table.py', repo / 'paper/i18n/translate_table.py')
    for f in sorted((paper / 'figures').glob('*.pdf')):
        cp(f, repo / 'paper/figures' / f.name)
    for code in TRANSLATED:
        d = paper / 'i18n' / code
        for f in ('main.tex', 'tab_tts.tex', 'tab_labels.json', 'ctexhook.sty'):
            if (d / f).exists():
                cp(d / f, repo / 'paper/i18n' / code / f)
        for f in sorted((d / 'figures').glob('*.pdf')):
            cp(f, repo / 'paper/i18n' / code / 'figures' / f.name)
        link = repo / 'paper/i18n' / code / 'references.bib'
        if not link.is_symlink():
            link.symlink_to('../../references.bib')
    for f in sorted((ROOT / 'up/scripts').glob('*.py')) + [ROOT / 'up/scripts/figure_labels.json']:
        cp(f, repo / 'scripts/dataset' / f.name)
    for f in sorted((ROOT / 'work/eval_mova').glob('*.py')) + [ROOT / 'work/stress_check.py', ROOT / 'work/cer.py']:
        cp(f, repo / 'scripts/eval' / f.name)
    for f in ('build.py', 'og.py', 'make_sample_text.py', 'sample_ids.json', 'sample_text.json', 'translations.json'):
        cp(HERE / f, repo / 'scripts/site' / f)


# label of the video's fullscreen button
FULLSCREEN = {
    'en': 'Fullscreen',
    'uk': 'На весь екран',
    'de': 'Vollbild',
    'fr': 'Plein écran',
    'es': 'Pantalla completa',
    'pt': 'Ecrã inteiro',
    'it': 'Schermo intero',
    'pl': 'Pełny ekran',
    'el': 'Πλήρης οθόνη',
    'tr': 'Tam ekran',
    'ar': 'ملء الشاشة',
    'he': 'מסך מלא',
    'zh': '全屏',
    'hi': 'पूर्ण स्क्रीन',
    'ja': '全画面表示',
    'ko': '전체 화면',
}


def page(t, res, ids, meta, have):
    p = t['prefix']
    names = [(k, REC[t['lang']] if k == 'gt' else en) for k, en, uk in SYSTEMS]
    out = [
        f'<!DOCTYPE html><html lang="{t["lang"]}" dir="{DIR.get(t["lang"], "ltr")}"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">',
        f'<title>{e(t["title"])}</title>',
        *head_tags(t),
        '<script>(()=>{const t=localStorage.getItem("theme")||(matchMedia("(prefers-color-scheme: dark)").matches'
        '?"dark":"light");document.documentElement.dataset.theme=t})()</script>',
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        f'<link rel="stylesheet" href="https://fonts.googleapis.com/css2?{FONTS.get(t["lang"], "")}'
        'family=Inter:opsz,wght@14..32,400..700&family=JetBrains+Mono:wght@400;500&display=swap">',
        f'<link rel="stylesheet" href="{p}style.css"></head><body><main>',
        '<nav><button type="button" class="theme" id="theme" aria-label="'
        + t['theme']
        + '" title="'
        + t['theme']
        + '"><svg class="moon" viewBox="0 0 16 16"><path d="M6 1a7 7 0 1 0 9 9A6 6 0 0 1 6 1z"/></svg>'
        '<svg class="sun" viewBox="0 0 16 16"><circle cx="8" cy="8" r="3.2"/><path d="M7.3 0h1.4v2.6H7.3zM7.3 13.4h1.4V16H7.3zM0 7.3h2.6v1.4H0zM13.4 7.3H16v1.4h-2.6zM2.1 3.1l1-1 1.8 1.8-1 1zM11.1 12.1l1-1 1.8 1.8-1 1zM2.1 12.9l1.8-1.8 1 1-1.8 1.8zM11.1 3.9l1.8-1.8 1 1-1.8 1.8z"/></svg></button>'
        + f'<label class="langsel"><span class="vh">{LANG_LABEL[t["lang"]]}</span>'
        '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1a7 7 0 1 0 0 14A7 7 0 0 0 8 1zm4.9 6.3h-2.2a11 11 0 0 0-.9-4 5.6 5.6 0 0 1 3.1 4zM8 2.5c.6.8 1.2 2.4 1.3 4.8H6.7C6.8 4.9 7.4 3.3 8 2.5zM6.2 3.3a11 11 0 0 0-.9 4H3.1a5.6 5.6 0 0 1 3.1-4zM3.1 8.7h2.2a11 11 0 0 0 .9 4 5.6 5.6 0 0 1-3.1-4zM8 13.5c-.6-.8-1.2-2.4-1.3-4.8h2.6c-.1 2.4-.7 4-1.3 4.8zm1.8-.8a11 11 0 0 0 .9-4h2.2a5.6 5.6 0 0 1-3.1 4z"/></svg>'
        f'<select onchange="location.href=this.value" aria-label="{LANG_LABEL[t["lang"]]}">'
        + ''.join(
            f'<option value="{p}{path}" lang="{code}"'
            + (' selected' if code == t['lang'] else '')
            + f'>{name}</option>'
            for code, name, path in LANGS
        )
        + '</select></label>'
        + '<noscript>'
        + ' '.join(
            f'<a href="{p}{path}" hreflang="{code}" lang="{code}">{name}</a>'
            for code, name, path in LANGS
            if code != t['lang']
        )
        + '</noscript></nav>',
        f'<h1>{e(t["title"])}</h1>',
        '<p class="authors"><b><a href="https://orcid.org/0000-0002-8272-2095">Yehor Smoliakov</a></b><br>'
        f'<a href="https://iits.org.ua/">{e(t["aff"])}</a></p>',
        '<div class="social">'
        + ''.join(
            f'<a href="{u}" aria-label="{n}" title="{n}" rel="me noopener" target="_blank"><svg viewBox="0 0 16 16" '
            f'aria-hidden="true"><path d="{d}"/></svg></a>'
            for n, u, d in SOCIAL
        )
        + '</div>',
        '<div class="buttons">' + ''.join(f'<a href="{u}">{e(n)}</a>' for n, u in t['links']) + '</div>',
        f'<h2>{t["h_abs"]}</h2><p>{e(J(t, t["abs"]))}</p>',
        f'<h2>{t["h_glance"]}</h2><div class="glance">'
        + ''.join(f'<div><b>{e(a)}</b><span>{e(b)}</span></div>' for a, b in t['glance'])
        + '</div>',
        f'<h2 id="recording">{RECV[t["lang"]][0]}</h2><figure class="recvid"><div class="vbox">'
        f'<video playsinline preload="none" poster="{p}assets/lada-recording.jpg" width="720" height="1280">'
        f'<source src="{p}assets/lada-recording.webm" type="video/webm">'
        f'<source src="{p}assets/IMG_4502.MP4" type="video/mp4"></video>'
        f'<button type="button" class="vplay" aria-label="{t["play"]}"><svg viewBox="0 0 16 16"><path class="i-play" d="M5 3l8 5-8 5z"/>'
        '<path class="i-pause" d="M4 3h3v10H4zM9 3h3v10H9z"/></svg></button>'
        f'<button type="button" class="vfull" aria-label="{FULLSCREEN[t["lang"]]}" title="{FULLSCREEN[t["lang"]]}"><svg viewBox="0 0 16 16"><path d="M2 2h5v2H4v3H2zM9 2h5v5h-2V4H9zM2 9h2v3h3v2H2zM12 9h2v5H9v-2h3z"/></svg></button>'
        '<div class="vbar"><i></i></div></div>'
        f'<figcaption>{e(RECV[t["lang"]][1])}<span class="vdur">0:15</span></figcaption></figure>',
        f'<h2 id="samples">{t["h_samples"]}</h2><p class="note">{e(J(t, t["samples_note"]))}</p>',
        '<div class="scroll wide"><table class="samples"><thead><tr><th>'
        + t['text']
        + '</th>'
        + ''.join(f'<th>{e(n)}</th>' for _, n in names)
        + '</tr></thead><tbody>',
    ]
    last = None
    for i in ids:
        v = meta[i]['voice']
        if v != last:
            out.append(
                f'<tr><td class="spk" colspan="{len(names) + 1}">{v}'
                + (f' <span class="tg">· {TG_LINK}</span>' if v == 'kateryna' else '')
                + '</td></tr>'
            )
            last = v
        cells = []
        for k, _ in names:
            if (k, i) in have:
                dur = sample_dur(k, i, meta)
                label = e(f'{t["play"]}: {dict(names)[k]}, {STRESSED[i]}')
                cells.append(
                    f'<td data-l="{e(dict(names)[k])}"><span class="pl" data-src="{p}{have[(k, i)]}"><button type="button" '
                    f'aria-label="{label}"><svg class="play" viewBox="0 0 14 14"><path d="M3 1.5v11l9.5-5.5z"/>'
                    f'</svg><svg class="pause" viewBox="0 0 14 14"><path d="M2.5 1.5h3v11h-3zM8.5 1.5h3v11h-3z"/>'
                    f'</svg></button><span class="bar"><i></i></span><time>{dur}</time></span></td>'
                )
            elif k == 'higgs':
                cells.append(f'<td class="note" data-l="{e(dict(names)[k])}">{t["pending"]}</td>')
            else:
                cells.append(f'<td class="note na" data-l="{e(dict(names)[k])}">{t["na"]}</td>')
        tl = (
            t['lang']
            if t['lang'] in ('de', 'fr', 'es', 'pt', 'it', 'pl', 'el', 'tr', 'ar', 'he', 'zh', 'hi', 'ja', 'ko')
            else 'en'
        )
        out.append(
            f'<tr><td class="txt"><span lang="uk" dir="ltr" class="src">{e(STRESSED[i])}</span><span class="tr" lang="{tl}" dir="{DIR.get(tl, "ltr")}">{e(TR[i][tl])}</span></td>'
            + ''.join(cells)
            + '</tr>'
        )
    out.append('</tbody></table></div>')
    out.append(
        f'<h2>{t["h_results"]}</h2><p class="note">'
        + e(J(t, t['results_note']).format(same=res['gt']['all']['sim'], other=res['sim_other_speaker']))
        + '</p>'
    )
    out.append(results_table(t, res))
    out.append(f'<h2 id="models">{t["h_models"]}</h2>')
    for g in ('eval', 'built'):
        out.append(f'<h3 class="grp">{t["g_" + g]}</h3><div class="cards">')
        for name, author, den, duk, links in MODELS[g]:
            out.append(
                f'<div class="card"><h3>{e(name)}</h3><div class="by">{t["by"]} <a href="{AUTHOR_URL[author]}">{e(author)}</a></div>'
                f'<p>{e({"en": den, "uk": duk}.get(t["lang"]) or model_desc(t["lang"], name))}</p><div class="links">'
                + ''.join(f'<a href="{u}">{e(n)}</a>' for n, u in links)
                + '</div></div>'
            )
        out.append('</div>')
    out.append(
        f'<h2 id="statistics">{t["h_figs"]}</h2><div class="slider" tabindex="0">'
        f'<button type="button" class="nav prev" aria-label="{t["prev"]}">&#8249;</button>'
        '<div class="track">'
    )
    for k, f in enumerate(FIGS):
        out.append(
            f'<figure class="slide{" cur" if k == 0 else ""}"><button type="button" class="zoomer" '
            f'aria-label="{t["zoom"]}: {e(t["figs"][f])}"><img src="{p}figures/{FIGDIR(t)}{f}.png" alt="{e(t["figs"][f])}" '
            f'loading="lazy"></button><figcaption>{k + 1} / {len(FIGS)} · {e(t["figs"][f])}</figcaption></figure>'
        )
    out.append(
        f'</div><button type="button" class="nav next" aria-label="{t["next"]}">&#8250;</button></div>'
        '<div class="thumbs">'
        + ''.join(
            f'<button type="button" class="thumb{" cur" if k == 0 else ""}" aria-label="{e(t["figs"][f])}">'
            f'<img src="{p}figures/{FIGDIR(t)}{f}.png" alt="" loading="lazy"></button>'
            for k, f in enumerate(FIGS)
        )
        + '</div>'
    )
    out.append(
        f'<dialog id="lightbox" aria-label="{t["zoom"]}"><div class="lb-bar"><span class="lb-cap"></span>'
        f'<span class="note">{t["zhint"]}</span><button type="button" class="lb-close" aria-label="{t["close"]}">'
        '&#215;</button></div><div class="lb-view"><img alt=""></div></dialog>'
    )
    out.append(f'<h2>{t["h_use"]}</h2><pre dir="ltr"><code>{e(USAGE)}</code></pre>')
    out.append(f'<h2>{t["h_cite"]}</h2><pre dir="ltr"><code>{e(BIB)}</code></pre>')
    out.append(f'<h2>{t["h_lic"]}</h2><p>{e(J(t, t["lic"])).replace("{TG}", TG_LINK)}</p>')
    out.append(f'<script src="{p}player.js" defer></script>')
    out.append(f'<footer>© 2026 Yehor Smoliakov · <a href="{HF}">{HF}</a></footer></main></body></html>')
    return '\n'.join(out) + '\n'


def main():
    repo = Path(sys.argv[1])
    ids = json.load(open(HERE / 'sample_ids.json'))
    STRESSED.update(json.load(open(HERE / 'sample_text.json')))  # text_stressed of the dataset (make_sample_text.py)
    meta = {m['id']: m for m in map(json.loads, open(EVAL / 'meta.jsonl'))}
    res = json.load(open(EVAL / 'results.json'))
    global SYSTEMS, CLONING  # a system appears once it has been scored
    SYSTEMS = [x for x in SYSTEMS if x[0] in res or x[0] == 'gt']
    CLONING = [k for k in CLONING if k in res]
    for code in TRANSLATED:  # translated paper: link it first, then the English original
        shutil.copy(ROOT / 'paper/i18n' / code / 'main.pdf', repo / f'opentts-uk.{code}.pdf')
        own, orig = PAPER_TR[code]
        T[code]['links'] = [(own, f'../opentts-uk.{code}.pdf'), (orig, '../opentts-uk.pdf'), T[code]['links'][-1]]
    have = build_samples(repo, ids, meta)
    (repo / 'figures').mkdir(exist_ok=True)
    for f in FIGS:
        src = (
            ROOT / 'up/assets' / 'phoneme_matrix.png'
            if f == 'phoneme_matrix'
            else ROOT / 'up/assets/figures' / f'{f}.png'
        )
        shutil.copy(src, repo / 'figures' / f'{f}.png')
    for code, _, _ in LANGS[1:]:  # translated figures (site/figs/<lang>/, made with FIG_LANG=<lang>)
        if (HERE / 'figs' / code).is_dir():
            (repo / 'figures' / code).mkdir(exist_ok=True)
            for f in FIGS:
                shutil.copy(HERE / 'figs' / code / f'{f}.png', repo / 'figures' / code / f'{f}.png')
    shutil.copy(ROOT / 'paper/main.pdf', repo / 'opentts-uk.pdf')
    (repo / 'style.css').write_text(CSS.lstrip())
    for code, _, path in LANGS:
        (repo / path).mkdir(exist_ok=True, parents=True)
        (repo / path / 'index.html').write_text(page(T[code], res, ids, meta, have))
    (repo / '.nojekyll').write_text('')
    sync_sources(repo)
    (repo / 'favicon.svg').write_text(FAVICON)
    (repo / 'player.js').write_text(PLAYER_JS)
    (repo / 'robots.txt').write_text(f'User-agent: *\nAllow: /\nSitemap: {SITE}sitemap.xml\n')
    (repo / 'sitemap.xml').write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">\n'
        + ''.join(
            f'<url><loc>{SITE}{p}</loc>'
            + ''.join(f'<xhtml:link rel="alternate" hreflang="{c}" href="{SITE}{q}"/>' for c, _, q in LANGS)
            + '</url>\n'
            for _, _, p in LANGS
        )
        + '</urlset>\n'
    )
    print('samples', len(have))


if __name__ == '__main__':
    main()
