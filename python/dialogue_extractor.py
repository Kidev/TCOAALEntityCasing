#!/usr/bin/env python3
import sys
import re

def extract_character_dialogue(file_path, character_name):
    """
    Extract all dialogue lines for a specific character from the dialogue.txt file.

    Args:
        file_path (str): Path to the dialogue.txt file
        character_name (str): Name of the character to extract dialogue for

    Returns:
        list: List of dialogue strings for the character
    """
    dialogues = []
    current_dialogue = None

    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            for line in file:
                line = line.rstrip('\n\r')

                # Check if this line starts a new dialogue entry
                # Pattern: #[ID] (Character Name)
                dialogue_match = re.match(r'^#\w+ \((.+?)\)$', line)
                if dialogue_match:
                    # If we had a previous dialogue being built, save it
                    if current_dialogue is not None:
                        dialogues.append(current_dialogue)
                        current_dialogue = None

                    # Check if this is the character we're looking for
                    char_in_line = dialogue_match.group(1)
                    if char_in_line == character_name:
                        # Mark that we're starting to collect dialogue for this character
                        current_dialogue = ""

                # Check if this line contains dialogue content
                # Pattern: : "dialogue text" or : continuation text
                elif line.startswith(': ') and current_dialogue is not None:
                    dialogue_content = line[2:]  # Remove ': ' prefix

                    if current_dialogue == "":
                        # First line of dialogue
                        current_dialogue = dialogue_content
                    else:
                        # Continuation line - add a space and append
                        # Remove any trailing whitespace and add the continuation
                        current_dialogue = current_dialogue.rstrip() + " " + dialogue_content

        # Don't forget the last dialogue if we were building one
        if current_dialogue is not None:
            dialogues.append(current_dialogue)

    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.")
        sys.exit(1)
    except Exception as e:
        print(f"Error reading file: {e}")
        sys.exit(1)

    return dialogues

def clean_dialogue_text(dialogue):
    """
    Clean up dialogue text by removing formatting codes and extra whitespace.

    Removes these formatting codes:
    - \\fi (italics)
    - \\fr (reset formatting)
    - \\fb (bold)
    - \\{ (font size increase)
    - \\} (font size decrease)
    - \\c[#] (color codes where # is 1-7)

    Args:
        dialogue (str): Raw dialogue text

    Returns:
        str: Cleaned dialogue text
    """
    # Remove specific formatting codes
    cleaned = re.sub(r'\\fi', '', dialogue)  # Format italics
    cleaned = re.sub(r'\\fr', '', cleaned)   # Format reset
    cleaned = re.sub(r'\\fb', '', cleaned)   # Bold text
    cleaned = re.sub(r'\\c\[\d+\]', '', cleaned)  # Color codes \c[1] to \c[7]
    cleaned = re.sub(r'\\{', '', cleaned)    # Font size increase
    cleaned = re.sub(r'\\}', '', cleaned)    # Font size decrease

    # Clean up extra whitespace that may result from removing formatting codes
    cleaned = re.sub(r'\s+', ' ', cleaned)
    cleaned = cleaned.strip()

    return cleaned

def main():
    if len(sys.argv) != 3:
        print("Usage: python script.py <dialogue.txt> <character_name>")
        print("Example: python script.py dialogue.txt \"Ashley\"")
        sys.exit(1)

    file_path = sys.argv[1]
    character_name = sys.argv[2]

    # Extract dialogues for the specified character
    dialogues = extract_character_dialogue(file_path, character_name)

    if not dialogues:
        print(f"No dialogue found for character '{character_name}'")
        return

    # Print each dialogue line
    for dialogue in dialogues:
        cleaned_dialogue = clean_dialogue_text(dialogue)
        if cleaned_dialogue:  # Only print non-empty dialogues
            print(cleaned_dialogue)

if __name__ == "__main__":
    main()
