"""Human names for classifier labels shown on the photo and the page."""

_LEAF_NAMES: dict[str, str] = {
    "Apple/Apple_scab": "Яблоня, парша",
    "Apple/Black_rot": "Яблоня, чёрная гниль",
    "Apple/Cedar_apple_rust": "Яблоня, ржавчина",
    "Apple/healthy": "Яблоня, лист здоров",
    "Blueberry/healthy": "Голубика, лист здоров",
    "Cherry/Powdery_mildew": "Вишня, мучнистая роса",
    "Cherry/healthy": "Вишня, лист здоров",
    "Corn/Cercospora_leaf_spot_Gray_leaf_spot": "Кукуруза, серая пятнистость",
    "Corn/Common_rust": "Кукуруза, ржавчина",
    "Corn/Northern_Leaf_Blight": "Кукуруза, северный гельминтоспориоз",
    "Corn/healthy": "Кукуруза, лист здоров",
    "Grape/Black_rot": "Виноград, чёрная гниль",
    "Grape/Esca_Black_Measles": "Виноград, эска",
    "Grape/Leaf_blight_Isariopsis_Leaf_Spot": "Виноград, пятнистость листьев",
    "Grape/healthy": "Виноград, лист здоров",
    "Orange/Haunglongbing_Citrus_greening": "Цитрус, позеленение",
    "Peach/Bacterial_spot": "Персик, бактериальная пятнистость",
    "Peach/healthy": "Персик, лист здоров",
    "Pepper_bell/Bacterial_spot": "Перец, бактериальная пятнистость",
    "Pepper_bell/healthy": "Перец, лист здоров",
    "Potato/Early_blight": "Картофель, альтернариоз",
    "Potato/Late_blight": "Картофель, фитофтороз",
    "Potato/healthy": "Картофель, лист здоров",
    "Raspberry/healthy": "Малина, лист здоров",
    "Soybean/healthy": "Соя, лист здоров",
    "Squash/Powdery_mildew": "Кабачок, мучнистая роса",
    "Strawberry/Leaf_scorch": "Земляника, ожог листьев",
    "Strawberry/healthy": "Земляника, лист здоров",
    "Tomato/Bacterial_spot": "Томат, бактериальная пятнистость",
    "Tomato/Early_blight": "Томат, альтернариоз",
    "Tomato/Late_blight": "Томат, фитофтороз",
    "Tomato/Leaf_Mold": "Томат, кладоспориоз",
    "Tomato/Septoria_leaf_spot": "Томат, септориоз",
    "Tomato/Spider_mites_Two_spotted_spider_mite": "Томат, паутинный клещ",
    "Tomato/Target_Spot": "Томат, мишеневидная пятнистость",
    "Tomato/Tomato_Yellow_Leaf_Curl_Virus": "Томат, жёлтая курчавость",
    "Tomato/Tomato_mosaic_virus": "Томат, мозаика",
    "Tomato/healthy": "Томат, лист здоров",
}


def leaf_title(label: str) -> str:
    """Return a short Russian name for a Plant/Condition label."""
    known = _LEAF_NAMES.get(label)
    if known is not None:
        return known
    return label.replace("_", " ").replace("/", ", ")
