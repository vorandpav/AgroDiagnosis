"""HTML growing-guide pages and the disease labels the index must cover."""

from __future__ import annotations

from pydantic import BaseModel


class GuideSource(BaseModel):
    """One extension page to split into TF-IDF chunks."""

    url: str
    crop: str
    disease: str
    pathogen: str


GUIDE_SOURCES: tuple[GuideSource, ...] = (
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/apple-malus-spp-scab",
        crop="Apple",
        disease="Apple scab",
        pathogen="Venturia inaequalis",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/apple-malus-spp-diplodia-canker",
        crop="Apple",
        disease="Black rot",
        pathogen="Botryosphaeria obtusa",
    ),
    GuideSource(
        url="https://hgic.clemson.edu/factsheet/cedar-apple-rust/",
        crop="Apple",
        disease="Cedar apple rust",
        pathogen="Gymnosporangium juniperi-virginianae",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/apple-malus-spp-powdery-mildew",
        crop="Apple",
        disease="Powdery mildew",
        pathogen="Podosphaera leucotricha",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/cherry-prunus-spp-powdery-mildew",
        crop="Cherry",
        disease="Powdery mildew",
        pathogen="Podosphaera clandestina",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/corn-zea-mays-leaf-spots-blights",
        crop="Corn",
        disease="Northern leaf blight",
        pathogen="Exserohilum turcicum",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/corn-zea-mays-common-rust",
        crop="Corn",
        disease="Common rust",
        pathogen="Puccinia sorghi",
    ),
    GuideSource(
        url="https://ohioline.osu.edu/factsheet/plpath-fru-24",
        crop="Grape",
        disease="Black rot",
        pathogen="Phyllosticta ampelicida",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/grape-vitis-spp-esca-young-esca-petri-disease",
        crop="Grape",
        disease="Esca",
        pathogen="Phaeomoniella chlamydospora",
    ),
    GuideSource(
        url="https://fruitscout.mgcafe.uky.edu/leaf-spots-grapes",
        crop="Grape",
        disease="Isariopsis leaf spot",
        pathogen="Pseudocercospora vitis",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/pepper-capsicum-spp-bacterial-spot",
        crop="Pepper",
        disease="Bacterial spot",
        pathogen="Xanthomonas euvesicatoria",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/potato-solanum-tuberosum-early-blight",
        crop="Potato",
        disease="Early blight",
        pathogen="Alternaria solani",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/potato-solanum-tuberosum-late-blight",
        crop="Potato",
        disease="Late blight",
        pathogen="Phytophthora infestans",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/squash-cucurbita-spp-powdery-mildew",
        crop="Squash",
        disease="Powdery mildew",
        pathogen="Podosphaera xanthii",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/strawberry-fragaria-spp-leaf-scorch",
        crop="Strawberry",
        disease="Leaf scorch",
        pathogen="Diplocarpon earlianum",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/tomato-solanum-lycopersicum-bacterial-spot",
        crop="Tomato",
        disease="Bacterial spot",
        pathogen="Xanthomonas perforans",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/tomato-solanum-lycopersicum-early-blight",
        crop="Tomato",
        disease="Early blight",
        pathogen="Alternaria solani",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/node/3620/print",
        crop="Tomato",
        disease="Late blight",
        pathogen="Phytophthora infestans",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/node/2833/print",
        crop="Tomato",
        disease="Leaf mold",
        pathogen="Passalora fulva",
    ),
    GuideSource(
        url="https://content.ces.ncsu.edu/septoria-leaf-spot-of-tomato",
        crop="Tomato",
        disease="Septoria leaf spot",
        pathogen="Septoria lycopersici",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/tomato-solanum-lycopersicum-tomato-mosaic",
        crop="Tomato",
        disease="Tomato mosaic virus",
        pathogen="Tomato mosaic virus",
    ),
    GuideSource(
        url="https://pnwhandbooks.org/plantdisease/host-disease/tomato-solanum-lycopersicum-tomato-yellow-leaf-curl",
        crop="Tomato",
        disease="Tomato yellow leaf curl virus",
        pathogen="Tomato yellow leaf curl virus",
    ),
)

REQUIRED_DISEASE_NEEDLES: dict[str, tuple[str, ...]] = {
    "Apple/Apple_scab": ("apple", "scab"),
    "Apple/Black_rot": ("apple", "black rot"),
    "Apple/Cedar_apple_rust": ("cedar", "apple", "rust"),
    "Cherry/Powdery_mildew": ("cherry", "powdery mildew"),
    "Corn/Cercospora_leaf_spot_Gray_leaf_spot": ("corn", "gray leaf spot"),
    "Corn/Common_rust": ("corn", "common rust"),
    "Corn/Northern_Leaf_Blight": ("corn", "northern"),
    "Grape/Black_rot": ("grape", "black rot"),
    "Grape/Esca_Black_Measles": ("grape", "esca"),
    "Grape/Leaf_blight_Isariopsis_Leaf_Spot": ("grape", "isariopsis"),
    "Orange/Haunglongbing_Citrus_greening": ("citrus greening",),
    "Peach/Bacterial_spot": ("peach", "bacterial spot"),
    "Pepper_bell/Bacterial_spot": ("pepper", "bacterial spot"),
    "Potato/Early_blight": ("potato", "early blight"),
    "Potato/Late_blight": ("potato", "late blight"),
    "Squash/Powdery_mildew": ("squash", "powdery mildew"),
    "Strawberry/Leaf_scorch": ("strawberry", "leaf scorch"),
    "Tomato/Bacterial_spot": ("tomato", "bacterial spot"),
    "Tomato/Early_blight": ("tomato", "early blight"),
    "Tomato/Late_blight": ("tomato", "late blight"),
    "Tomato/Leaf_Mold": ("tomato", "leaf mold"),
    "Tomato/Septoria_leaf_spot": ("tomato", "septoria"),
    "Tomato/Spider_mites_Two_spotted_spider_mite": ("spider mite",),
    "Tomato/Target_Spot": ("tomato", "target spot"),
    "Tomato/Tomato_mosaic_virus": ("tomato", "mosaic"),
    "Tomato/Tomato_Yellow_Leaf_Curl_Virus": ("tomato", "yellow leaf curl"),
}
