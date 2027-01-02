try:
    from .radar import generate
except ImportError:
    from radar import generate


def main():
    prompt = input("Prompt : ")
    print(generate(prompt))


if __name__ == "__main__":
    main()
