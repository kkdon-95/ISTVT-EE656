import os, glob
for src_tag, dst in [("ff", "test_ff"), ("celeb", "test_celeb")]:
    for cls in ["real", "fake"]:
        for d in glob.glob(f"mixed_seqs/test/{cls}/{src_tag}_*"):
            out = f"{dst}/test/{cls}/{os.path.basename(d)}"
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if not os.path.exists(out): os.symlink(os.path.abspath(d), out)
    print(dst, "ready")
