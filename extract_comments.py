import json
import bz2
from argparse import ArgumentParser
from tqdm import tqdm

def main():
    parser = ArgumentParser(description='Extract comments from Reddit bz2 archives')
    parser.add_argument('-f', '--file', required=True, help='Path to the bz2 file')
    parser.add_argument('-o', '--output', required=True, help='Output file path')
    parser.add_argument('-s', '--subreddit', default=None, help='Filter by subreddit (optional)')
    parser.add_argument('-l', '--limit', type=int, default=None, help='Limit number of comments to extract')
    parser.add_argument('-pb', '--progress', action='store_true', help='Show progress bar')
    args = parser.parse_args()
    
    count = 0
    total_processed = 0
    
    print(f'Extracting comments from {args.file}...')
    if args.subreddit:
        print(f'Filtering for subreddit: /r/{args.subreddit}')
    if args.limit:
        print(f'Limit: {args.limit} comments')
    
    with bz2.BZ2File(args.file, 'r') as source_file, open(args.output, 'w', encoding='utf-8') as out_file:
        iterator = tqdm(source_file) if args.progress else source_file
        
        for line in iterator:
            try:
                comment = json.loads(line)
                total_processed += 1
                
                # Debug: print first few subreddits found
                if total_processed <= 5:
                    print(f"Sample subreddit found: {comment.get('subreddit', 'N/A')}")
                
                # Filter by subreddit if specified
                if args.subreddit and comment.get('subreddit', '').lower() != args.subreddit.lower():
                    continue
                
                # Write matching comment
                count += 1
                out_file.write(json.dumps(comment) + '\n')
                
                # Check limit
                if args.limit and count >= args.limit:
                    break
                    
            except json.JSONDecodeError as e:
                if total_processed == 0:
                    print(f"JSON decode error on first line: {e}")
                continue
    
    print(f'\nTotal comments processed: {total_processed}')
    print(f'Comments extracted: {count}')
    print(f'Output written to: {args.output}')

if __name__ == '__main__':
    main()
