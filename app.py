import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Radiology Report Summarizer",
    page_icon="🩻",
    layout="wide"
)


# ============================================================
# DEFAULT INSTRUCTION
# ============================================================

DEFAULT_INSTRUCTION = (
    "You are a radiology report summarization assistant.\n\n"
    "Summarize the medical findings into a concise clinical impression.\n"
    "Preserve every clinically significant abnormality, disease, or finding.\n"
    "Do NOT describe a report as normal if any abnormality is present.\n"
    "Do not omit findings such as: pneumonia, edema, pneumothorax, pleural "
    "effusion, mass, nodule, fracture, consolidation, atelectasis, or cardiomegaly.\n"
    "Preserve uncertainty when the radiologist expresses it (e.g. 'may represent', 'versus').\n"
    "Do not invent information not present in the findings."
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>

        /* Main application */
        .main {
            padding-top: 1.5rem;
        }

        .stApp {
            background-color: #ffffff !important;
        }


        /* Header */
        .header-card {
            background-color: #1e3a8a !important;
            color: #ffffff !important;
            padding: 24px 28px;
            border-radius: 16px;
            margin-bottom: 24px;
        }

        .header-card h1 {
            margin: 0;
            font-size: 1.7rem;
            color: #ffffff !important;
        }

        .header-card p {
            margin: 8px 0 0;
            color: #dbeafe !important;
            font-size: 0.95rem;
        }


        /* Section headings */
        .section-heading {
            color: #111827 !important;
            font-size: 1.35rem;
            font-weight: 700;
            margin-top: 8px;
            margin-bottom: 14px;
        }


        /* Generated output */
        .output-card {
            background-color: #f0fdf4 !important;
            color: #14532d !important;
            border-radius: 14px;
            padding: 24px 28px;
            border: 2px solid #16a34a;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
            font-size: 1.15rem;
            line-height: 1.6;
            font-weight: 500;
            word-wrap: break-word;
        }


        /* Limitation warning */
        .warning-card {
            background-color: #fef3c7 !important;
            color: #78350f !important;
            border: 2px solid #f59e0b;
            padding: 16px 20px;
            border-radius: 10px;
            font-size: 0.9rem;
            margin-top: 18px;
        }


        /* Input box label */
        .input-description {
            color: #4b5563;
            font-size: 0.9rem;
            margin-bottom: 8px;
        }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="header-card">
        <h1>🩻 Radiology Report Summarizer</h1>
        <p>
            Fine-tuned Qwen2.5-0.5B-Instruct (LoRA/PEFT) · V3 ·
            Academic proof-of-concept — not for real diagnostic use
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    base_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    adapter_path = "./medical_report_summarizer_v3"

    # Use Apple Silicon GPU if available
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        dtype=torch.float32
    )

    # Load LoRA adapter
    model = PeftModel.from_pretrained(
        base_model,
        adapter_path
    )

    # Move model to device
    model.to(device)

    # Evaluation mode
    model.eval()

    return model, tokenizer, device


# ============================================================
# MODEL LOADING
# ============================================================

with st.spinner("Loading model..."):
    model, tokenizer, device = load_model()


# ============================================================
# SESSION STATE
# ============================================================

if "summary" not in st.session_state:
    st.session_state.summary = None

if "full_prompt" not in st.session_state:
    st.session_state.full_prompt = None


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ Settings")

    max_new_tokens = st.slider(
        "Max output length (tokens)",
        20,
        200,
        100,
        step=10,
        help=(
            "Controls the maximum number of tokens "
            "the model can generate."
        ),
    )

    st.divider()

    st.header("📝 Instruction Prompt")

    st.caption(
        "This is the instruction given to the model "
        "before your report. Edit it to see how wording "
        "changes the output."
    )

    instruction = st.text_area(
        "Instruction",
        value=DEFAULT_INSTRUCTION,
        height=260
    )


# ============================================================
# MAIN CONTENT
# ============================================================

col1, col2 = st.columns(
    [1, 1],
    gap="large"
)


# ============================================================
# LEFT COLUMN — INPUT REPORT
# ============================================================

with col1:

    st.markdown(
        '<div class="section-heading">📄 Input Report</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="input-description">'
        'Paste the radiology findings below or upload a .txt report.'
        '</div>',
        unsafe_allow_html=True
    )

    with st.form("summarize_form"):

        uploaded_file = st.file_uploader(
            "Upload a .txt report",
            type=["txt"]
        )

        report_text = st.text_area(
            "Findings text",
            height=250,
            placeholder=(
                "Paste radiology findings here, "
                "or upload a .txt report..."
            )
        )

        submitted = st.form_submit_button(
            "🔍 Generate Summary",
            type="primary",
            use_container_width=True
        )


    # ========================================================
    # GENERATE SUMMARY
    # ========================================================

    if submitted:

        # Read uploaded file if provided
        if uploaded_file is not None:

            final_text = uploaded_file.read().decode(
                "utf-8"
            )

        else:

            final_text = report_text


        # Check empty input
        if not final_text.strip():

            st.warning(
                "Please enter or upload a radiology report first."
            )

        else:

            # ------------------------------------------------
            # CREATE PROMPT
            # ------------------------------------------------

            prompt = (
                f"### Instruction:\n"
                f"{instruction}\n\n"
                f"### Medical Report:\n"
                f"{final_text}\n\n"
                f"### Summary:\n"
            )


            # ------------------------------------------------
            # TOKENIZE
            # ------------------------------------------------

            inputs = tokenizer(
                prompt,
                return_tensors="pt"
            ).to(device)


            # ------------------------------------------------
            # GENERATE
            # ------------------------------------------------

            with st.spinner("Generating summary..."):

                with torch.no_grad():

                    gen_kwargs = dict(
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id
                    )

                    outputs = model.generate(
                        **inputs,
                        **gen_kwargs
                    )


            # ------------------------------------------------
            # DECODE OUTPUT
            # ------------------------------------------------

            generated_text = tokenizer.decode(
                outputs[0],
                skip_special_tokens=True
            )


            # Extract only the summary
            summary = generated_text.split(
                "### Summary:\n"
            )[-1].strip()


            # ------------------------------------------------
            # SAVE TO SESSION STATE
            # ------------------------------------------------

            st.session_state.summary = summary

            st.session_state.full_prompt = prompt


# ============================================================
# RIGHT COLUMN — GENERATED IMPRESSION
# ============================================================

with col2:

    st.markdown(
        '<div class="section-heading">✅ Generated Impression</div>',
        unsafe_allow_html=True
    )

    if st.session_state.summary:

        st.markdown(
            f"""
            <div class="output-card">
                {st.session_state.summary}
            </div>
            """,
            unsafe_allow_html=True
        )

        # ----------------------------------------------------
        # FULL PROMPT
        # ----------------------------------------------------

        with st.expander(
            "View full prompt sent to the model"
        ):

            st.code(
                st.session_state.full_prompt,
                language="text"
            )

    else:

        st.info(
            "Enter a report on the left and click "
            "**Generate Summary**."
        )


    # ========================================================
    # LIMITATION NOTICE
    # ========================================================

    st.markdown(
        """
        <div class="warning-card">

        ⚠️ <strong>Limitation notice:</strong>

        This model is a fine-tuning proof-of-concept trained
        on ~3,300 chest X-ray reports.

        It performs reasonably on common findings but is
        unreliable on rare ones such as fracture, mass,
        and pneumothorax.

        It can miss real abnormalities or state findings
        not present in the source text.

        <strong>Not for clinical use.</strong>

        </div>
        """,
        unsafe_allow_html=True
    )
