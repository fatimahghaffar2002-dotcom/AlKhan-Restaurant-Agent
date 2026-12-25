
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

client = Client()

dataset_name = "alkhan-restaurant-tests"


# CREATE DATASET
if not client.has_dataset(dataset_name=dataset_name):

    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description="Evaluation dataset for AlKhan Restaurant AI Agent"
    )

    examples = [

        {
            "inputs": {
                "question": "How many branches does AlKhan Restaurant have?"
            },
            "outputs": {
                "must_include": "six branches"
            }
        },

        {
            "inputs": {
                "question": "Name the AlKhan Restaurant branches."
            },
            "outputs": {
                "must_include": "Shahdara Town"
            }
        },

        {
            "inputs": {
                "question": "What are the Hi-Tea timings?"
            },
            "outputs": {
                "must_include": "3:00 PM"
            }
        },

        {
            "inputs": {
                "question": "Which branches offer Hi-Tea?"
            },
            "outputs": {
                "must_include": "Gulberg III"
            }
        },

        {
            "inputs": {
                "question": "When is Sunday breakfast available?"
            },
            "outputs": {
                "must_include": "10:00 AM"
            }
        },

        {
            "inputs": {
                "question": "Does AlKhan guarantee allergen-free food?"
            },
            "outputs": {
                "must_include": "cannot guarantee allergen-free"
            }
        },

        {
            "inputs": {
                "question": "When is a reservation confirmed?"
            },
            "outputs": {
                "must_include": "restaurant responds"
            }
        },

        {
            "inputs": {
                "question": "When was AlKhan Restaurant established?"
            },
            "outputs": {
                "must_include": "1991"
            }
        }

    ]

    # ADD EXAMPLES TO DATASET
    for example in examples:

        client.create_example(
            inputs=example["inputs"],
            outputs=example["outputs"],
            dataset_id=dataset.id
        )

    print("AlKhan Dataset created successfully!")

else:
    print("AlKhan Dataset already exists!")
