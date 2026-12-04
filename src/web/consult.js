const form = document.getElementById("consult-form");
const fileInput = document.getElementById("consult-file");
const noteInput = document.getElementById("consult-note");
const submitButton = document.getElementById("consult-submit");
const submitLabel = submitButton.querySelector(".submit-label");
const drop = document.getElementById("consult-drop");
const preview = document.getElementById("consult-preview");
const errorBox = document.getElementById("consult-error");
const pending = document.getElementById("consult-pending");
const pendingText = document.getElementById("consult-pending-text");
const result = document.getElementById("consult-result");
const image = document.getElementById("consult-image");
const message = document.getElementById("consult-message");
const leaves = document.getElementById("consult-leaves");
const queries = document.getElementById("consult-queries");
const citations = document.getElementById("consult-citations");

const LEAF_NAMES = {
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
};

const SECTION_NAMES = {
  identity: "что это",
  symptoms: "признаки",
  conditions: "условия",
  cultural: "уход",
  chemical: "препараты",
};

const PENDING_LINES = [
  "Смотрю снимок",
  "Ищу лист в кадре",
  "Сверяюсь со справочником",
];

let pendingTimer = 0;

function leafTitle(label) {
  return LEAF_NAMES[label] || String(label).replaceAll("_", " ").replace("/", ", ");
}

function advicePhrase(advice) {
  if (advice === "cited") {
    return "диагноз уверенный";
  }
  if (advice === "withheld") {
    return "недостаточно уверенно, уход не советуем";
  }
  return advice;
}

function showError(text) {
  errorBox.hidden = false;
  errorBox.textContent = text;
  result.hidden = true;
}

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderMessage(text) {
  message.replaceChildren();
  const blocks = escapeHtml(text).split(/\n{2,}/);
  for (const block of blocks) {
    const paragraph = document.createElement("p");
    paragraph.innerHTML = block
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replaceAll("\n", "<br>");
    message.append(paragraph);
  }
}

function setList(node, items, renderItem) {
  const heading = node.previousElementSibling;
  node.replaceChildren();
  const empty = items.length === 0;
  node.hidden = empty;
  if (heading) {
    heading.hidden = empty;
  }
  for (const item of items) {
    node.append(renderItem(item));
  }
}

function renderConsult(payload) {
  errorBox.hidden = true;
  result.hidden = false;
  renderMessage(payload.message || "");
  const photo = image.closest("figure");
  if (payload.status === "diagnosed" && payload.annotated_image_base64) {
    image.hidden = false;
    if (photo) {
      photo.hidden = false;
    }
    image.src = `data:image/png;base64,${payload.annotated_image_base64}`;
  } else {
    image.hidden = true;
    if (photo) {
      photo.hidden = true;
    }
    image.removeAttribute("src");
  }
  setList(leaves, payload.leaves || [], (leaf) => {
    const item = document.createElement("li");
    item.className = leaf.advice;
    const title = document.createElement("strong");
    title.textContent = leafTitle(leaf.label);
    const detail = document.createElement("span");
    const percent = Math.round(leaf.confidence * 100);
    const modelVersion = leaf.model_version;
    detail.textContent = `${percent}% · ${advicePhrase(leaf.advice)}`;
    item.title = `модель ${modelVersion}`;
    item.append(title, detail);
    return item;
  });
  setList(queries, payload.queries || [], (query) => {
    const item = document.createElement("li");
    item.textContent = query;
    return item;
  });
  setList(citations, payload.citations || [], (hit) => {
    const item = document.createElement("li");
    const link = document.createElement("a");
    link.href = hit.source_url;
    link.target = "_blank";
    link.rel = "noreferrer";
    const section = SECTION_NAMES[hit.section] || hit.section;
    link.textContent = `${hit.crop} · ${hit.disease} · ${section}`;
    item.append(link);
    return item;
  });
  result.scrollIntoView({ behavior: "smooth", block: "start" });
}

function showPreview(file) {
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  drop.classList.add("has-file");
  drop.querySelector(".drop-title").textContent = file.name;
  drop.querySelector(".drop-hint").textContent = "Нажмите, чтобы заменить снимок";
}

function startPending() {
  let step = 0;
  pending.hidden = false;
  pendingText.textContent = PENDING_LINES[0];
  submitLabel.textContent = "Смотрю…";
  pendingTimer = window.setInterval(() => {
    step = (step + 1) % PENDING_LINES.length;
    pendingText.textContent = PENDING_LINES[step];
  }, 1600);
}

function stopPending() {
  window.clearInterval(pendingTimer);
  pending.hidden = true;
  submitLabel.textContent = "Спросить";
}

fileInput.addEventListener("change", () => {
  const selected = fileInput.files && fileInput.files[0];
  if (selected) {
    showPreview(selected);
  }
});

drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  drop.classList.add("drag");
});

drop.addEventListener("dragleave", () => {
  drop.classList.remove("drag");
});

drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("drag");
  const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
  if (!file) {
    return;
  }
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  showPreview(file);
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const selected = fileInput.files && fileInput.files[0];
  if (!selected) {
    showError("Выберите фото.");
    return;
  }
  const formData = new FormData();
  formData.append("file", selected);
  formData.append("note", noteInput.value);
  submitButton.disabled = true;
  errorBox.hidden = true;
  startPending();
  try {
    const response = await fetch("/api/v1/consult", { method: "POST", body: formData });
    const body = await response.json();
    if (!response.ok) {
      showError(typeof body.detail === "string" ? body.detail : "Сервис недоступен");
      return;
    }
    renderConsult(body);
  } catch (error) {
    showError("Не удалось дождаться ответа.");
  } finally {
    stopPending();
    submitButton.disabled = false;
  }
});
