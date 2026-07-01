#!/usr/bin/env python
import argparse, os, urllib, urllib.request, tempfile, time, sys, json, random
from tqdm import tqdm
from os.path import join

FILELIST_URL = 'misc/filelist.json'
DEEPFEAKES_DETECTION_URL = 'misc/deepfake_detection_filenames.json'
DATASETS = {
    'original': 'original_sequences/youtube',
    'Deepfakes': 'manipulated_sequences/Deepfakes',
    'Face2Face': 'manipulated_sequences/Face2Face',
    'FaceSwap': 'manipulated_sequences/FaceSwap',
    'NeuralTextures': 'manipulated_sequences/NeuralTextures',
}
COMPRESSION = ['raw', 'c23', 'c40']
TYPE = ['videos', 'masks', 'models']
SERVERS = ['EU', 'EU2', 'CA']

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('output_path', type=str)
    p.add_argument('-d', '--dataset', type=str, default='all', choices=list(DATASETS.keys()) + ['all'])
    p.add_argument('-c', '--compression', type=str, default='raw', choices=COMPRESSION)
    p.add_argument('-t', '--type', type=str, default='videos', choices=TYPE)
    p.add_argument('-n', '--num_videos', type=int, default=None)
    p.add_argument('--server', type=str, default='EU', choices=SERVERS)
    a = p.parse_args()
    if a.server == 'EU': u = 'http://canis.vc.in.tum.de:8100/'
    elif a.server == 'EU2': u = 'http://kaldir.vc.in.tum.de/faceforensics/'
    else: u = 'http://falas.cmpt.sfu.ca:8100/'
    a.tos_url = u + 'webpage/FaceForensics_TOS.pdf'
    a.base_url = u + 'v3/'
    return a

def download_file(url, out_file):
    d = os.path.dirname(out_file)
    if not os.path.isfile(out_file):
        fh, tmp = tempfile.mkstemp(dir=d); os.close(fh)
        urllib.request.urlretrieve(url, tmp)
        os.rename(tmp, out_file)
    else:
        tqdm.write('skip ' + out_file)

def download_files(filenames, base_url, out):
    os.makedirs(out, exist_ok=True)
    for f in tqdm(filenames):
        download_file(base_url + f, join(out, f))

def main(a):
    print('TOS:', a.tos_url); input('Press Enter to continue...')
    dpath = DATASETS[a.dataset]
    pairs = json.loads(urllib.request.urlopen(a.base_url + '/' + FILELIST_URL).read().decode('utf-8'))
    filelist = []
    if 'original' in dpath:
        for pr in pairs: filelist += pr
    else:
        for pr in pairs:
            filelist.append('_'.join(pr)); filelist.append('_'.join(pr[::-1]))
    if a.num_videos: filelist = filelist[:a.num_videos]
    vurl = a.base_url + '{}/{}/{}/'.format(dpath, a.compression, a.type)
    out = join(a.output_path, dpath, a.compression, a.type)
    print('Output:', out)
    download_files([f + '.mp4' for f in filelist], vurl, out)

if __name__ == '__main__':
    main(parse_args())
