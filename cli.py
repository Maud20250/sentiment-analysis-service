
import argparse
import requests
import json


def main():
    parser = argparse.ArgumentParser(
        description="Sentiment Analysis CLI"
    )

    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Text to analyze"
    )

    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8080/predict",
        help="API endpoint URL"
    )

    args = parser.parse_args()

    payload = {"text": args.text}

    try:
        response = requests.post(args.url, json=payload)
        response.raise_for_status()

        print(json.dumps(response.json(), indent=4))

    except requests.exceptions.RequestException as error:
        print(f"API request failed: {error}")


if __name__ == "__main__":
    main()
