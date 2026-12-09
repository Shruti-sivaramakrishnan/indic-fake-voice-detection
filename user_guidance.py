"""Plain-language, verdict-aware safety guidance for Voice Guard users.

The reporting routes below are Government of India services. They are kept
separate from the model result: a Voice Guard score is a screening signal, not
proof that a caller committed fraud.
"""

from __future__ import annotations

from dataclasses import dataclass


CYBERCRIME_URL = "https://www.cybercrime.gov.in/"
SANCHAR_SAATHI_URL = "https://sancharsaathi.gov.in/"
FINANCIAL_FRAUD_HELPLINE = "1930"
EMERGENCY_HELPLINE = "112"


@dataclass(frozen=True)
class GuidanceStep:
    title: str
    body: str


@dataclass(frozen=True)
class GuidancePlan:
    verdict: str
    eyebrow: str
    title: str
    intro: str
    steps: tuple[GuidanceStep, ...]
    evidence_title: str
    evidence_body: str
    caution: str
    suspected_report_label: str
    victim_report_label: str
    call_label: str


_COPY = {
    "English": {
        "eyebrow": "SAFETY GUIDANCE",
        "title": "What to do next",
        "intro": {
            "real": "The clip looks more like genuine speech, but that does not verify the caller's identity or intent.",
            "fake": "The clip contains synthetic-speech signals. Pause before acting and verify the request independently.",
            "uncertain": "The result is inconclusive. Treat an unexpected or urgent request cautiously until you verify it.",
        },
        "first": {
            "real": ("Keep normal safeguards", "Do not share an OTP, PIN, password, bank detail, or payment solely because the voice sounds familiar."),
            "fake": ("Stop and do not act", "Do not send money, share codes, install an app, or follow links from the caller. End the call if you feel pressured."),
            "uncertain": ("Pause the request", "Do not pay or share sensitive information while the caller's identity is still uncertain."),
        },
        "steps": (
            ("Verify another way", "Call the person or organisation using a number you already trust, such as one saved earlier or listed on an official website. Do not use a number supplied during the suspicious contact."),
            ("Preserve the original material", "Keep the original audio, phone number, date and time, messages, screenshots, and any transaction reference. Do not edit or repeatedly re-export the recording."),
            ("Choose the correct reporting route", "For a suspicious call, SMS, or WhatsApp message with no loss, use Sanchar Saathi and choose Chakshu. If money was sent or you became a victim, immediately call 1930, contact your bank or payment provider, and file at the National Cyber Crime Reporting Portal."),
            ("Secure affected accounts", "If you disclosed a credential or installed an app, contact the relevant bank or service from a trusted device, block affected payment methods, and change compromised passwords. For immediate danger, call 112 or local police."),
        ),
        "evidence_title": "What to submit with a complaint",
        "evidence_body": "Attach the original recording and available call or transaction records. You may also attach the Voice Guard automated analysis PDF from the Evidence report tab, but label it as a screening result—not proof of identity, fraud, or deception.",
        "caution": "Do not confront or publicly accuse someone based only on this model result. Authorities should assess the complete evidence.",
        "suspected": "Report a suspicious communication",
        "victim": "Report a cybercrime",
        "call": "Call 1930 if money was sent",
    },
    "Hindi": {
        "eyebrow": "सुरक्षा मार्गदर्शन",
        "title": "अब आगे क्या करें",
        "intro": {
            "real": "क्लिप वास्तविक आवाज़ जैसी लगती है, लेकिन इससे कॉल करने वाले की पहचान या इरादा सत्यापित नहीं होता।",
            "fake": "क्लिप में सिंथेटिक आवाज़ के संकेत मिले हैं। कोई कदम उठाने से पहले रुकें और अनुरोध को स्वतंत्र रूप से सत्यापित करें।",
            "uncertain": "नतीजा अनिर्णायक है। किसी अनपेक्षित या तुरंत किए जाने वाले अनुरोध को सत्यापन तक सावधानी से लें।",
        },
        "first": {
            "real": ("सामान्य सावधानी रखें", "सिर्फ़ आवाज़ परिचित लगने पर OTP, PIN, पासवर्ड, बैंक जानकारी या भुगतान साझा न करें।"),
            "fake": ("रुकें और कार्रवाई न करें", "पैसे न भेजें, कोड साझा न करें, ऐप इंस्टॉल न करें और कॉलर के लिंक न खोलें। दबाव महसूस हो तो कॉल समाप्त करें।"),
            "uncertain": ("अनुरोध रोक दें", "पहचान स्पष्ट होने तक भुगतान या संवेदनशील जानकारी साझा न करें।"),
        },
        "steps": (
            ("दूसरे तरीके से पुष्टि करें", "व्यक्ति या संस्था को पहले से भरोसेमंद नंबर पर कॉल करें। संदिग्ध संपर्क में दिए गए नंबर का उपयोग न करें।"),
            ("मूल सामग्री सुरक्षित रखें", "मूल ऑडियो, फोन नंबर, तारीख-समय, संदेश, स्क्रीनशॉट और लेन-देन संदर्भ सुरक्षित रखें। रिकॉर्डिंग संपादित न करें।"),
            ("सही रिपोर्टिंग विकल्प चुनें", "नुकसान के बिना संदिग्ध कॉल, SMS या WhatsApp के लिए Sanchar Saathi में Chakshu चुनें। पैसे गए हों तो तुरंत 1930, अपने बैंक/भुगतान सेवा और National Cyber Crime Reporting Portal से संपर्क करें।"),
            ("प्रभावित खाते सुरक्षित करें", "क्रेडेंशियल साझा किया या ऐप इंस्टॉल किया हो तो भरोसेमंद डिवाइस से बैंक/सेवा से संपर्क करें, भुगतान साधन ब्लॉक करें और पासवर्ड बदलें। तत्काल खतरे में 112 या स्थानीय पुलिस को कॉल करें।"),
        ),
        "evidence_title": "शिकायत के साथ क्या जमा करें",
        "evidence_body": "मूल रिकॉर्डिंग और उपलब्ध कॉल या लेन-देन रिकॉर्ड संलग्न करें। Evidence report टैब से Voice Guard की स्वचालित PDF भी जोड़ सकते हैं, लेकिन इसे केवल स्क्रीनिंग नतीजा बताएं—पहचान या धोखाधड़ी का प्रमाण नहीं।",
        "caution": "केवल मॉडल नतीजे के आधार पर किसी पर आरोप न लगाएं। पूरे साक्ष्य का आकलन अधिकारी करें।",
        "suspected": "संदिग्ध संचार रिपोर्ट करें",
        "victim": "साइबर अपराध रिपोर्ट करें",
        "call": "पैसे गए हों तो 1930 कॉल करें",
    },
    "Tamil": {
        "eyebrow": "பாதுகாப்பு வழிகாட்டல்",
        "title": "அடுத்து என்ன செய்ய வேண்டும்",
        "intro": {
            "real": "இந்தக் குரல் இயல்பானதாகத் தோன்றினாலும், அழைப்பவரின் அடையாளம் அல்லது நோக்கம் உறுதிப்படுத்தப்படவில்லை.",
            "fake": "இந்தக் கிளிப்பில் செயற்கைக் குரல் அறிகுறிகள் உள்ளன. செயல்படுவதற்கு முன் நிறுத்தி, கோரிக்கையை தனியாகச் சரிபார்க்கவும்.",
            "uncertain": "முடிவு தெளிவற்றது. எதிர்பாராத அல்லது அவசர கோரிக்கையை சரிபார்க்கும் வரை எச்சரிக்கையுடன் அணுகவும்.",
        },
        "first": {
            "real": ("வழக்கமான பாதுகாப்பைத் தொடருங்கள்", "குரல் தெரிந்ததாக இருப்பதால் மட்டும் OTP, PIN, கடவுச்சொல், வங்கி விவரம் அல்லது பணம் பகிர வேண்டாம்."),
            "fake": ("நிறுத்துங்கள்; செயல்பட வேண்டாம்", "பணம் அனுப்பாதீர்கள், குறியீடுகளைப் பகிராதீர்கள், செயலியை நிறுவாதீர்கள், அழைப்பவர் அனுப்பிய இணைப்பைத் திறக்காதீர்கள்."),
            "uncertain": ("கோரிக்கையை நிறுத்தி வையுங்கள்", "அடையாளம் உறுதியாகும் வரை பணம் அல்லது ரகசிய தகவலைப் பகிர வேண்டாம்."),
        },
        "steps": (
            ("வேறு வழியில் சரிபார்க்கவும்", "முன்பே நம்பிய எண்ணை அல்லது அதிகாரப்பூர்வ இணையதள எண்ணைப் பயன்படுத்தி நபர் அல்லது நிறுவனத்தை அழைக்கவும். சந்தேகத் தொடர்பில் கொடுத்த எண்ணைப் பயன்படுத்த வேண்டாம்."),
            ("அசல் ஆதாரத்தைப் பாதுகாக்கவும்", "அசல் ஆடியோ, தொலைபேசி எண், தேதி-நேரம், செய்திகள், திரைப்பிடிப்புகள் மற்றும் பரிவர்த்தனை விவரங்களைச் சேமிக்கவும். பதிவைத் திருத்த வேண்டாம்."),
            ("சரியான புகார் வழியைத் தேர்ந்தெடுக்கவும்", "இழப்பு இல்லாத சந்தேக அழைப்பு, SMS அல்லது WhatsApp செய்திக்கு Sanchar Saathi-யில் Chakshu-ஐத் தேர்ந்தெடுக்கவும். பணம் அனுப்பியிருந்தால் உடனே 1930, உங்கள் வங்கி/பணம் செலுத்தும் சேவை மற்றும் National Cyber Crime Reporting Portal-ஐ அணுகவும்."),
            ("பாதிக்கப்பட்ட கணக்குகளைப் பாதுகாக்கவும்", "ரகசியத் தகவலை வழங்கியிருந்தாலோ செயலியை நிறுவியிருந்தாலோ, நம்பகமான சாதனத்தில் வங்கி/சேவையை அணுகி பணப்பரிவர்த்தனைகளைத் தடுத்து கடவுச்சொற்களை மாற்றவும். உடனடி ஆபத்தில் 112 அல்லது உள்ளூர் காவல்துறையை அழைக்கவும்."),
        ),
        "evidence_title": "புகாருடன் என்ன சமர்ப்பிக்க வேண்டும்",
        "evidence_body": "அசல் பதிவு மற்றும் கிடைக்கும் அழைப்பு அல்லது பரிவர்த்தனை பதிவுகளை இணைக்கவும். Evidence report தாவலில் உள்ள Voice Guard தானியங்கி PDF-யையும் இணைக்கலாம்; அது அடையாளம் அல்லது மோசடிக்கான சான்று அல்ல, ஒரு முதற்கட்ட ஆய்வு முடிவு என்று குறிப்பிடவும்.",
        "caution": "இந்த மாதிரி முடிவை மட்டும் வைத்து ஒருவரை குற்றம் சாட்டவோ பொதுவில் குற்றஞ்சாட்டவோ வேண்டாம். முழு ஆதாரத்தையும் அதிகாரிகள் மதிப்பிட வேண்டும்.",
        "suspected": "சந்தேகத் தொடர்பைப் புகாரளிக்கவும்",
        "victim": "சைபர் குற்றத்தைப் புகாரளிக்கவும்",
        "call": "பணம் அனுப்பியிருந்தால் 1930 அழைக்கவும்",
    },
    "Kannada": {
        "eyebrow": "ಸುರಕ್ಷತಾ ಮಾರ್ಗದರ್ಶನ",
        "title": "ಮುಂದೆ ಏನು ಮಾಡಬೇಕು",
        "intro": {
            "real": "ಕ್ಲಿಪ್ ನೈಜ ಮಾತಿನಂತೆ ಕಾಣುತ್ತದೆ, ಆದರೆ ಕರೆ ಮಾಡಿದವರ ಗುರುತು ಅಥವಾ ಉದ್ದೇಶ ಇದರಿಂದ ದೃಢವಾಗುವುದಿಲ್ಲ.",
            "fake": "ಕ್ಲಿಪ್‌ನಲ್ಲಿ ಕೃತಕ ಮಾತಿನ ಸಂಕೇತಗಳಿವೆ. ಕ್ರಮ ಕೈಗೊಳ್ಳುವ ಮೊದಲು ನಿಲ್ಲಿಸಿ ಮತ್ತು ವಿನಂತಿಯನ್ನು ಸ್ವತಂತ್ರವಾಗಿ ಪರಿಶೀಲಿಸಿ.",
            "uncertain": "ಫಲಿತಾಂಶ ಅನಿರ್ಣಾಯಕವಾಗಿದೆ. ಅನಿರೀಕ್ಷಿತ ಅಥವಾ ತುರ್ತು ವಿನಂತಿಯನ್ನು ಪರಿಶೀಲಿಸುವವರೆಗೆ ಎಚ್ಚರಿಕೆಯಿಂದ ಪರಿಗಣಿಸಿ.",
        },
        "first": {
            "real": ("ಸಾಮಾನ್ಯ ಸುರಕ್ಷತೆಯನ್ನು ಮುಂದುವರಿಸಿ", "ಧ್ವನಿ ಪರಿಚಿತವಾಗಿದೆ ಎಂಬ ಕಾರಣಕ್ಕೆ ಮಾತ್ರ OTP, PIN, ಪಾಸ್‌ವರ್ಡ್, ಬ್ಯಾಂಕ್ ವಿವರ ಅಥವಾ ಹಣವನ್ನು ಹಂಚಿಕೊಳ್ಳಬೇಡಿ."),
            "fake": ("ನಿಲ್ಲಿಸಿ; ಕ್ರಮ ಕೈಗೊಳ್ಳಬೇಡಿ", "ಹಣ ಕಳುಹಿಸಬೇಡಿ, ಕೋಡ್ ಹಂಚಿಕೊಳ್ಳಬೇಡಿ, ಆ್ಯಪ್ ಸ್ಥಾಪಿಸಬೇಡಿ ಅಥವಾ ಕರೆ ಮಾಡಿದವರು ನೀಡಿದ ಲಿಂಕ್ ತೆರೆಯಬೇಡಿ."),
            "uncertain": ("ವಿನಂತಿಯನ್ನು ತಡೆಹಿಡಿಯಿರಿ", "ಗುರುತು ಖಚಿತವಾಗುವವರೆಗೆ ಹಣ ಅಥವಾ ಸೂಕ್ಷ್ಮ ಮಾಹಿತಿಯನ್ನು ಹಂಚಿಕೊಳ್ಳಬೇಡಿ."),
        },
        "steps": (
            ("ಬೇರೆ ಮಾರ್ಗದಲ್ಲಿ ಪರಿಶೀಲಿಸಿ", "ಮೊದಲೇ ವಿಶ್ವಾಸವಿರುವ ಸಂಖ್ಯೆ ಅಥವಾ ಅಧಿಕೃತ ವೆಬ್‌ಸೈಟ್‌ನ ಸಂಖ್ಯೆಯಿಂದ ವ್ಯಕ್ತಿ ಅಥವಾ ಸಂಸ್ಥೆಗೆ ಕರೆ ಮಾಡಿ. ಅನುಮಾನಾಸ್ಪದ ಸಂಪರ್ಕದಲ್ಲಿ ನೀಡಿದ ಸಂಖ್ಯೆಯನ್ನು ಬಳಸಬೇಡಿ."),
            ("ಮೂಲ ಮಾಹಿತಿಯನ್ನು ಸುರಕ್ಷಿತವಾಗಿಡಿ", "ಮೂಲ ಆಡಿಯೊ, ಫೋನ್ ಸಂಖ್ಯೆ, ದಿನಾಂಕ-ಸಮಯ, ಸಂದೇಶಗಳು, ಸ್ಕ್ರೀನ್‌ಶಾಟ್‌ಗಳು ಮತ್ತು ವಹಿವಾಟಿನ ವಿವರಗಳನ್ನು ಉಳಿಸಿ. ರೆಕಾರ್ಡಿಂಗ್ ಸಂಪಾದಿಸಬೇಡಿ."),
            ("ಸರಿಯಾದ ವರದಿ ಮಾರ್ಗ ಆಯ್ಕೆಮಾಡಿ", "ನಷ್ಟವಿಲ್ಲದ ಅನುಮಾನಾಸ್ಪದ ಕರೆ, SMS ಅಥವಾ WhatsApp ಸಂದೇಶಕ್ಕೆ Sanchar Saathi ಯಲ್ಲಿ Chakshu ಆಯ್ಕೆಮಾಡಿ. ಹಣ ಕಳುಹಿಸಿದ್ದರೆ ತಕ್ಷಣ 1930, ನಿಮ್ಮ ಬ್ಯಾಂಕ್/ಪಾವತಿ ಸೇವೆ ಮತ್ತು National Cyber Crime Reporting Portal ಅನ್ನು ಸಂಪರ್ಕಿಸಿ."),
            ("ಪೀಡಿತ ಖಾತೆಗಳನ್ನು ಸುರಕ್ಷಿತಗೊಳಿಸಿ", "ಕ್ರೆಡೆನ್ಶಿಯಲ್ ಹಂಚಿಕೊಂಡಿದ್ದರೆ ಅಥವಾ ಆ್ಯಪ್ ಸ್ಥಾಪಿಸಿದ್ದರೆ ವಿಶ್ವಾಸಾರ್ಹ ಸಾಧನದಿಂದ ಬ್ಯಾಂಕ್/ಸೇವೆಯನ್ನು ಸಂಪರ್ಕಿಸಿ, ಪಾವತಿ ವಿಧಾನಗಳನ್ನು ತಡೆದು ಪಾಸ್‌ವರ್ಡ್ ಬದಲಿಸಿ. ತಕ್ಷಣದ ಅಪಾಯದಲ್ಲಿ 112 ಅಥವಾ ಸ್ಥಳೀಯ ಪೊಲೀಸರಿಗೆ ಕರೆ ಮಾಡಿ."),
        ),
        "evidence_title": "ದೂರಿನೊಂದಿಗೆ ಏನು ಸಲ್ಲಿಸಬೇಕು",
        "evidence_body": "ಮೂಲ ರೆಕಾರ್ಡಿಂಗ್ ಮತ್ತು ಲಭ್ಯವಿರುವ ಕರೆ ಅಥವಾ ವಹಿವಾಟು ದಾಖಲೆಗಳನ್ನು ಲಗತ್ತಿಸಿ. Evidence report ಟ್ಯಾಬ್‌ನ Voice Guard ಸ್ವಯಂಚಾಲಿತ PDF ಕೂಡ ಸೇರಿಸಬಹುದು; ಆದರೆ ಅದನ್ನು ಗುರುತು ಅಥವಾ ವಂಚನೆಯ ಸಾಕ್ಷ್ಯವಲ್ಲ, ಸ್ಕ್ರೀನಿಂಗ್ ಫಲಿತಾಂಶ ಎಂದು ಗುರುತಿಸಿ.",
        "caution": "ಈ ಮಾದರಿ ಫಲಿತಾಂಶದ ಆಧಾರದ ಮೇಲೆ ಮಾತ್ರ ಯಾರನ್ನೂ ಆರೋಪಿಸಬೇಡಿ. ಸಂಪೂರ್ಣ ಸಾಕ್ಷ್ಯವನ್ನು ಅಧಿಕಾರಿಗಳು ಪರಿಶೀಲಿಸಬೇಕು.",
        "suspected": "ಅನುಮಾನಾಸ್ಪದ ಸಂಪರ್ಕ ವರದಿ ಮಾಡಿ",
        "victim": "ಸೈಬರ್ ಅಪರಾಧ ವರದಿ ಮಾಡಿ",
        "call": "ಹಣ ಕಳುಹಿಸಿದ್ದರೆ 1930 ಕರೆ ಮಾಡಿ",
    },
}


def get_guidance_plan(verdict: str, language: str = "English") -> GuidancePlan:
    """Return localized safety steps for a model verdict."""
    normalized_verdict = str(verdict).lower()
    if normalized_verdict not in {"real", "fake", "uncertain"}:
        normalized_verdict = "uncertain"
    copy = _COPY.get(language, _COPY["English"])
    first_title, first_body = copy["first"][normalized_verdict]
    steps = (GuidanceStep(first_title, first_body),) + tuple(
        GuidanceStep(title, body) for title, body in copy["steps"]
    )
    return GuidancePlan(
        verdict=normalized_verdict,
        eyebrow=copy["eyebrow"],
        title=copy["title"],
        intro=copy["intro"][normalized_verdict],
        steps=steps,
        evidence_title=copy["evidence_title"],
        evidence_body=copy["evidence_body"],
        caution=copy["caution"],
        suspected_report_label=copy["suspected"],
        victim_report_label=copy["victim"],
        call_label=copy["call"],
    )
