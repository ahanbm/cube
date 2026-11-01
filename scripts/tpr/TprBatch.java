import java.io.*;
import cs.threephase.Search;

/**
 * Solves 4x4 facelet strings read one per line from stdin, printing one tagged
 * result line per cube: "OK <moves>" or "ERROR <exception>".
 *
 * TPR's own `solver` entry point reloads its lookup tables for every cube; this
 * loads them once. Lines without an OK/ERROR tag may appear too, because TPR
 * prints diagnostics to stdout before some failures; readers should skip them.
 *
 * Usage: java -cp threephase.jar:twophase.jar:. TprBatch <table-dir>
 */
public class TprBatch {

    public static void main(String[] args) throws IOException {
        File dir = new File(args.length > 0 ? args[0] : ".");
        loadOrBuild(new File(dir, "twophase.data"), true);
        loadOrBuild(new File(dir, "threephase.data"), false);

        Search search = new Search();
        search.with_rotation = false;  // no trailing whole-cube rotation

        BufferedReader in = new BufferedReader(new InputStreamReader(System.in));
        PrintStream out = System.out;
        out.println("READY");
        out.flush();

        String line;
        while ((line = in.readLine()) != null) {
            line = line.trim();
            if (line.isEmpty()) {
                continue;
            }
            try {
                out.println("OK " + search.solution(line).trim());
            } catch (Throwable t) {  // TPR has a known ArrayIndexOutOfBounds bug on some states
                out.println("ERROR " + t.toString().replace('\n', ' '));
            }
            out.flush();
        }
    }

    private static void loadOrBuild(File file, boolean twophase) throws IOException {
        if (file.exists()) {
            try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
                if (twophase) cs.min2phase.Tools.initFrom(in); else cs.threephase.Tools.initFrom(in);
            }
        } else {
            try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(file)))) {
                if (twophase) cs.min2phase.Tools.saveTo(out); else cs.threephase.Tools.saveTo(out);
            }
        }
    }
}
