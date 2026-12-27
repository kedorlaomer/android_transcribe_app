# Called from native code by name.
-keepclasseswithmembernames,includedescriptorclasses class dev.notune.transcribe.engine.Native {
    native <methods>;
}
-keepclasseswithmembernames,includedescriptorclasses class dev.notune.transcribe.engine.NpuNative {
    native <methods>;
}
-keepattributes SourceFile,LineNumberTable
-renamesourcefileattribute SourceFile
