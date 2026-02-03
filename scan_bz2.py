
import itertools, codecs, lzma, json, bz2, io
import zstandard as zstd
from pprint import pprint
from argparse import ArgumentParser
from tqdm import tqdm

DEFAULT_LOCATION = '.'

# Example to run: python scan_bz2.py -f RC_2017-10.bz2 -s amitheasshole
def main():
    parser = ArgumentParser()
    parser.add_argument('-f', '--file', dest='file', help='The file to read comments from.', default=None, type=str)
    #parser.add_argument('-p', '--posts', dest='posts', help='Get the post content instead of ids.', default=False, action='store_true')
    parser.add_argument('-rd', '--root_dir', dest='root_dir', help='Location of the post files.', default=DEFAULT_LOCATION, type=str)
    parser.add_argument('-s', '--subreddit', dest='subreddit', help='Subreddit to scan for.', default=None, type=str)
    parser.add_argument('-pb', '--progress_bars', dest='progress_bars', help='If set, progress bars for reading files will appear, but using this option can be much slower', default=False, action='store_true')
    parser.add_argument('-l', '--limit', dest='limit', help='Limit the number of samples to extract.', default=None, type=int)
    opt = parser.parse_args()

    no_ext = opt.file[:-len(opt.file.split('.')[-1])-1]
    ext = opt.file[len(no_ext)+1:]
    out_file = open(opt.subreddit + '_' + no_ext, 'w')
    count = 0

    if opt.subreddit != None:
        print('Scanning ' + opt.file + ' for subreddit /r/' + opt.subreddit + '...')

        if ext in ['bz2', 'xz']:
            source_file = None
            if ext == 'bz2':
                source_file = bz2.BZ2File(opt.file, 'r')
            elif ext == 'xz':
                source_file = lzma.open(opt.file, 'rt')
            line_count = None
            if opt.progress_bars:
                line_count = get_lc(opt.file)
            for line in tqdm(source_file, total=line_count):
                # For testing
                pprint(json.loads(line))
                input()
    
                # Check subreddit
                comment = json.loads(line)
                if comment['subreddit'].lower() == opt.subreddit.lower():
                    count += 1
                    #pprint(comment)
                    out_file.write(json.dumps(comment) + '\n')
                    out_file.flush()
                    
                    # Stop if limit reached
                    if opt.limit and count >= opt.limit:
                        break
        elif ext == 'zst':
            with open(opt.file, 'rb') as source_file:
                dctx = zstd.ZstdDecompressor(max_window_size=2147483648)
                with dctx.stream_reader(source_file) as reader:
                    wrap = io.BufferedReader(reader)
                    while True:
                        line = wrap.readline()
                        if line is None:
                            break
                        comment = json.loads(line)
                        if comment['subreddit'].lower() == opt.subreddit.lower():
                            count += 1
                            out_file.write(json.dumps(comment) + '\n')
                            out_file.flush()
                            
                            # Stop if limit reached
                            if opt.limit and count >= opt.limit:
                                break

        print('Total posts found: ' + str(count))

    else:
        print('No scan option added. Current functions supported include: subreddit (-s,--subreddit). Add one of these options and try again')

    out_file.close()

def get_lc(fname):
    bzf = bz2.BZ2File(fname, 'r')
    data = bz2.decompress(open(fname, 'rb').read())
    return data.count(b"\n")

if __name__ == '__main__':
    main()
