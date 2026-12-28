from local_models import load_detector, load_paraphraser, release_models


def main() -> None:
    print("Downloading and validating the local paraphrase model...")
    load_paraphraser(allow_download=True)
    print("Paraphrase model is ready.")
    release_models()

    print("Downloading and validating the local AI-text detector...")
    load_detector(allow_download=True)
    print("AI-text detector is ready.")
    release_models()
    print("Both model files are cached locally. They can run offline.")


if __name__ == "__main__":
    main()
