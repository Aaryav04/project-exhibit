from langchain_community.document_loaders.csv_loader import CSVLoader


def load_csv(file_path: str):
    loader = CSVLoader(
    file_path=file_path,
    csv_args={
        "delimiter": ",",
        "fieldnames": ["category", "question", "answer"],
    },
)

    data = loader.load()
    return data